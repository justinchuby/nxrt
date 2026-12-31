//! Portable request-time sampling coefficients. Only the training grid is constant.
use super::*;
use nxrt_ir::TensorData;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Spacing {
    Leading { offset: usize },
    Linspace,
    Trailing,
}

impl Spacing {
    pub fn offset(self) -> usize {
        match self {
            Self::Leading { offset } => offset,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Prediction {
    Epsilon,
    Velocity,
}

#[derive(Clone, Copy)]
pub enum Solver {
    Ddim {
        prediction: Prediction,
        terminal_one: bool,
    },
    Euler {
        prediction: Prediction,
    },
    Pndm {
        terminal_one: bool,
    },
}

impl Solver {
    pub fn prediction(self) -> Prediction {
        match self {
            Self::Ddim { prediction, .. } | Self::Euler { prediction } => prediction,
            Self::Pndm { .. } => Prediction::Epsilon,
        }
    }

    /// Whether a negative training index selects unit signal and no noise.
    pub fn terminal_one(self) -> bool {
        match self {
            Self::Ddim { terminal_one, .. } | Self::Pndm { terminal_one } => terminal_one,
            Self::Euler { .. } => false,
        }
    }
}

pub enum Grid {
    /// Cumulative training signal powers for epsilon prediction, linspace
    /// spacing and second-order DPM-Solver++ with a zero final sigma.
    DpmMidpoint { alpha: Vec<f64> },
    Discrete {
        alpha: Vec<f64>,
        spacing: Spacing,
        solver: Solver,
    },
    /// Default scheduler linspace between shifted training endpoints.
    FlowLinspace {
        shift: f64,
        training_steps: usize,
        /// Multiplier from scheduler sigma to model time.
        time_scale: f32,
    },
    /// Explicit unit sigmas from 1 to 1 / steps, in normalized time.
    Flow { shift: FlowShift },
}

/// Static scale or exponential interpolation over the spatial patch count.
#[derive(Clone, Copy)]
pub enum FlowShift {
    Fixed(f64),
    Exponential {
        base_tokens: usize,
        base: f64,
        slope: f64,
    },
}

impl FlowShift {
    /// Inspect the source schedule at one packed image length.
    pub fn at(self, packed_tokens: Option<usize>) -> Result<f64> {
        let value = match self {
            Self::Fixed(scale) => scale,
            Self::Exponential {
                base_tokens,
                base,
                slope,
            } => {
                let n = packed_tokens
                    .filter(|&n| n != 0)
                    .ok_or_else(|| invalid("provide packed image token count"))?;
                (base + slope * (n as f64 - base_tokens as f64)).exp()
            }
        };
        if !(value as f32).is_normal() || value <= 0. {
            return Err(invalid("expected a positive finite normal FP32 flow shift"));
        }
        Ok(value)
    }

    fn build(self, op: &mut OpBuilder<'_>, latent: Option<&Value>) -> Result<Value> {
        let Self::Exponential {
            base_tokens,
            base,
            slope,
        } = self
        else {
            return op.constant(&TensorData::from_raw(
                F,
                vec![],
                (self.at(None)? as f32).to_le_bytes().to_vec(),
            ));
        };
        if !(base as f32).is_finite() || !(slope as f32).is_finite() {
            return Err(invalid("nonfinite dynamic shift parameters"));
        }
        let grid = patch_grid(op, latent.ok_or_else(|| invalid("missing latent shape"))?)?;
        let h = column(op, &grid, 0)?;
        let w = column(op, &grid, 1)?;
        let tokens = op.mul(&h, &w)?;
        let n = op.cast(&tokens, F)?;
        let delta = op.onnx("Sub", &[(&n).into(), Input::F32(base_tokens as f32)], &[])?;
        let offset = op.onnx("Mul", &[(&delta).into(), Input::F32(slope as f32)], &[])?;
        let mu = op.onnx("Add", &[(&offset).into(), Input::F32(base as f32)], &[])?;
        let scale = op.onnx("Exp", &[(&mu).into()], &[])?;
        let low = op.onnx(
            "GreaterOrEqual",
            &[(&scale).into(), Input::F32(f32::MIN_POSITIVE)],
            &[],
        )?;
        let high = op.onnx("LessOrEqual", &[(&scale).into(), Input::F32(f32::MAX)], &[])?;
        let valid = op.onnx("And", &[(&low).into(), (&high).into()], &[])?;
        let guard = valid_index(op, &valid)?;
        let guard = op.cast(&guard, F)?;
        op.add(&scale, &guard)
    }
}

pub(super) fn rows_and_count<const N: usize>(
    op: &mut OpBuilder<'_>,
    values: [Value; N],
) -> Result<(Value, Value)> {
    // Flow schedules use the same unit vector for both gains.
    let mut cols: Vec<Value> = Vec::with_capacity(N);
    for (i, v) in values.iter().enumerate() {
        let col = match values[..i].iter().position(|other| other == v) {
            Some(j) => cols[j].clone(),
            None => op.reshape_to(v, &[-1, 1])?,
        };
        cols.push(col);
    }
    let rows = op.onnx(
        "Concat",
        &cols.iter().map(Into::into).collect::<Vec<_>>(),
        &[("axis", Attribute::Int(1))],
    )?;
    let shape = op.shape(&rows)?;
    let count = column(op, &shape, 0)?;
    Ok((rows, count))
}

// Interpolate training sigmas, never alpha or the final input scale.
fn linspace_sigma(
    op: &mut OpBuilder<'_>,
    values: &Value,
    index: &Value,
    divisor: &Value,
    last: i64,
) -> Result<(Value, Value)> {
    let numerator = op.onnx("Mul", &[index.into(), Input::I64(last)], &[])?;
    // Keep the integral part exact even when index * last exceeds 2^24.
    let lo = op.div(&numerator, divisor)?;
    let whole = op.mul(&lo, divisor)?;
    let rem = op.sub(&numerator, &whole)?;
    let rem = op.cast(&rem, F)?;
    let denominator = op.cast(divisor, F)?;
    let fraction = op.div(&rem, &denominator)?;
    let base = op.cast(&lo, F)?;
    let time = op.add(&base, &fraction)?;
    let hi = op.onnx("Add", &[(&lo).into(), Input::I64(1)], &[])?;
    let hi = op.onnx("Min", &[(&hi).into(), Input::I64(last)], &[])?;
    let a = gather(op, values, &lo)?;
    let b = gather(op, values, &hi)?;
    let fraction = op.sub(&time, &base)?;
    let difference = op.sub(&b, &a)?;
    let extra = op.mul(&difference, &fraction)?;
    Ok((time, op.add(&a, &extra)?))
}

// Diffusers rounds discrete coordinates to nearest, ties to even.
// Keep the ratio integral so large training grids cannot lose a step in f32.
fn rounded_ratio(op: &mut OpBuilder<'_>, index: &Value, n: i64, steps: &Value) -> Result<Value> {
    let numerator = op.onnx("Mul", &[index.into(), Input::I64(n)], &[])?;
    let q = op.div(&numerator, steps)?;
    let product = op.mul(&q, steps)?;
    let r = op.sub(&numerator, &product)?;
    let twice = op.add(&r, &r)?;
    let odd = op.onnx("Mod", &[(&q).into(), Input::I64(2)], &[])?;
    let adjusted = op.add(&twice, &odd)?;
    let up = op.onnx("Greater", &[(&adjusted).into(), steps.into()], &[])?;
    let bump = op.cast(&up, DataType::Int64)?;
    op.add(&q, &bump)
}

fn trailing_time(op: &mut OpBuilder<'_>, index: &Value, n: i64, steps: &Value) -> Result<Value> {
    let rounded = rounded_ratio(op, index, n, steps)?;
    op.onnx("Sub", &[(&rounded).into(), Input::I64(1)], &[])
}

fn table(op: &mut OpBuilder<'_>, values: impl Iterator<Item = f32>) -> Result<Value> {
    let data: Vec<_> = values.flat_map(f32::to_le_bytes).collect();
    op.constant(&TensorData::from_raw(F, vec![data.len() / 4], data))
}
fn gather(op: &mut OpBuilder<'_>, data: &Value, index: &Value) -> Result<Value> {
    op.onnx("Gather", &[data.into(), index.into()], &[])
}
fn shift_sigma(op: &mut OpBuilder<'_>, u: &Value, unit: &Value, shift: Input<'_>) -> Result<Value> {
    let numerator = op.onnx("Mul", &[u.into(), shift], &[])?;
    let rest = op.sub(unit, u)?;
    let denominator = op.add(&rest, &numerator)?;
    op.div(&numerator, &denominator)
}

// Use the next retained sigma, including the terminal zero.
fn next_sigma(op: &mut OpBuilder<'_>, s: &Value, keep: &Value, seq: &Value) -> Result<Value> {
    let zero = table(op, std::iter::once(0.))?;
    let padded = op.onnx(
        "Concat",
        &[s.into(), (&zero).into()],
        &[("axis", Attribute::Int(0))],
    )?;
    let next = op.sub(keep, seq)?;
    gather(op, &padded, &next)
}

// Fold the prediction basis into the two solver coefficients once per
// schedule. Neither the denoiser nor the per-step latent graph changes.
fn euler_gains(
    op: &mut OpBuilder,
    prediction: Prediction,
    unit: &Value,
    scale: &Value,
    s: &Value,
    next: &Value,
) -> Result<(Value, Value)> {
    let delta = op.sub(next, s)?;
    if prediction == Prediction::Epsilon {
        return Ok((unit.clone(), delta));
    }
    // x0 = x / (1+s²) - v*s/sqrt(1+s²). Scale each sigma before
    // multiplying to avoid cancellation at the terminal zero.
    let scaled = op.mul(s, scale)?;
    let prior = op.mul(next, scale)?;
    let product = op.mul(&scaled, &prior)?;
    let squared = op.mul(scale, scale)?;
    Ok((op.add(&squared, &product)?, op.mul(&delta, scale)?))
}

// Skipped-PRK startup evaluates a second model coordinate with the
// previous update gains. After an edit skips one row the first two
// model times coincide, but the retry still uses the original gains.
fn coordinates(
    op: &mut OpBuilder,
    keep: &Value,
    top: &Value,
    retry_last: Option<Value>,
) -> Result<(Value, Value)> {
    let start = if retry_last.is_some() { keep } else { top };
    let seq = op.onnx(
        "Range",
        &[start.into(), Input::I64(-1), Input::I64(-1)],
        &[],
    )?;
    let Some(full) = retry_last else {
        return Ok((seq.clone(), seq));
    };
    let retry_gain = op.onnx("Min", &[(&full).into(), keep.into()], &[])?;
    let retry_time = op.onnx("Sub", &[(&retry_gain).into(), Input::I64(1)], &[])?;
    let skipped_one = op.onnx("Equal", &[keep.into(), (&full).into()], &[])?;
    let first = op.onnx(
        "Where",
        &[(&skipped_one).into(), top.into(), (&retry_gain).into()],
        &[],
    )?;
    let head = op.onnx("Equal", &[(&seq).into(), keep.into()], &[])?;
    let second = op.onnx("Equal", &[(&seq).into(), top.into()], &[])?;
    let base = op.onnx(
        "Where",
        &[(&head).into(), (&first).into(), (&seq).into()],
        &[],
    )?;
    let mut replace =
        |v: &Value| op.onnx("Where", &[(&second).into(), v.into(), (&base).into()], &[]);
    Ok((replace(&retry_time)?, replace(&retry_gain)?))
}

/// Fixed schedules have no strength port. A request override keeps the
/// original f64 default when selected, including at floor boundaries.
#[derive(Clone, Copy)]
pub enum EditStrength {
    Fixed(f64),
    Request { default: f64 },
}

/// Coefficients fixed by the grid for every row, including edit subranges.
#[derive(Clone, Copy)]
pub struct Step {
    shape: LatentShape,
    unit_input: bool,
    unit_state: bool,
}

impl Step {
    /// Prepare either one timestep per sample or one shared across guidance branches.
    pub fn prepare(
        self,
        limits: Limits,
        guided: bool,
        dtype: DataType,
        shared: bool,
    ) -> Result<Graph> {
        if self.unit_input {
            self.shape
                .prepare_unscaled(limits, guided, dtype, shared, 1.)
        } else {
            self.shape.prepare_rows(limits, guided, dtype, shared, 4)
        }
    }

    /// Condition a spatial denoiser without widening the solver state.
    /// Only the noisy channels receive the schedule's input scaling.
    pub fn prepare_inpaint(self, limits: Limits, guided: bool) -> Result<Graph> {
        let LatentShape::Spatial { channels, .. } = self.shape else {
            return Err(invalid("inpainting requires spatial samples"));
        };
        let mut g = GraphBuilder::new(limits);
        let mut dims = self.shape.dims(&mut g, guided)?;
        let state = g.input("state", F, dims.clone())?;
        let masked = g.input("masked", F, dims.clone())?;
        dims[1] = 1.into();
        let mask = g.input("mask", F, dims)?;
        channels
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("inpainting width overflow"))?;
        let row = schedule_row(&mut g, 4)?;
        let mut op = g.ops();
        let time = column(&mut op, &row, 0)?;
        let sample = if self.unit_input {
            state.clone()
        } else {
            let scale = column(&mut op, &row, 1)?;
            op.mul(&state, &scale)?
        };
        let x = op.onnx(
            "Concat",
            &[(&sample).into(), (&mask).into(), (&masked).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        prepare_batch(&mut g, &state, x, time, guided, false)?;
        g.finish()
    }

    /// Apply the first-order update using the grid's state gain.
    pub fn solver(self, limits: Limits, dtype: DataType) -> Result<Graph> {
        self.shape.solver_rows(limits, dtype, self.unit_state)
    }
}

impl Grid {
    /// Specialize only exact unit columns. All other gains stay request-dependent.
    pub fn step(&self, shape: LatentShape) -> Step {
        let (unit_input, unit_state) = match self {
            Self::DpmMidpoint { .. } => (true, false),
            Self::Flow { .. } | Self::FlowLinspace { .. } => (true, true),
            Self::Discrete { solver, .. } => match solver {
                Solver::Euler { prediction } => (false, *prediction == Prediction::Epsilon),
                Solver::Ddim { .. } | Solver::Pndm { .. } => (true, false),
            },
        };
        Step {
            shape,
            unit_input,
            unit_state,
        }
    }

    /// Flow matching truncates the skipped prefix. Discrete schedules truncate
    /// the retained suffix. Keep the subtraction order at floating-point ties.
    pub fn edit_steps(&self, steps: usize, strength: f64) -> Result<usize> {
        if !(1..=10000).contains(&steps) {
            return Err(invalid("expected 1 to 10000 inference steps"));
        }
        if !(strength > 0. && strength <= 1.) {
            return Err(invalid("edit strength must be in (0, 1]"));
        }
        let keep = self.retained_count(steps, strength);
        if keep == 0 {
            return Err(invalid("edit strength must retain at least one step"));
        }
        Ok(keep)
    }

    fn retained_count(&self, steps: usize, strength: f64) -> usize {
        let product = steps as f64 * strength;
        match self {
            Self::Flow { .. } | Self::FlowLinspace { .. } => {
                steps - (steps as f64 - product) as usize
            }
            _ => product as usize,
        }
    }

    fn retained_steps(
        &self,
        op: &mut OpBuilder<'_>,
        steps: &Value,
        max: usize,
        default: f64,
        request: Option<(Value, Value)>,
    ) -> Result<Value> {
        self.edit_steps(max, default)?;
        let count = if default == 1. {
            steps.clone()
        } else {
            // The CPU frontend uses f64. Preserve its exact floor without
            // requiring double arithmetic from the execution provider.
            let lengths = table(
                op,
                (0..=max).map(|n| self.retained_count(n, default) as f32),
            )?;
            let k = gather(op, &lengths, steps)?;
            op.cast(&k, DataType::Int64)?
        };
        let count = if let Some((strength, n)) = request {
            let product = op.mul(&n, &strength)?;
            let within = op.onnx("LessOrEqual", &[(&strength).into(), Input::F32(1.)], &[])?;
            let positive = op.onnx("Greater", &[(&strength).into(), Input::F32(0.)], &[])?;
            let valid = op.onnx("And", &[(&within).into(), (&positive).into()], &[])?;
            // Mask invalid values before casting. The extent guard rejects empty schedules.
            let safe = op.onnx(
                "Where",
                &[(&valid).into(), (&product).into(), Input::F32(0.)],
                &[],
            )?;
            let k = match self {
                Self::Flow { .. } | Self::FlowLinspace { .. } => {
                    let skipped = op.sub(&n, &safe)?;
                    let skipped = op.cast(&skipped, DataType::Int64)?;
                    op.sub(steps, &skipped)?
                }
                _ => op.cast(&safe, DataType::Int64)?,
            };
            // Explicitly resubmitting the metadata default must replay the
            // omitted request, even when f32 multiplication rounds up a step.
            let replay = op.onnx(
                "Equal",
                &[(&strength).into(), Input::F32(default as f32)],
                &[],
            )?;
            op.onnx(
                "Where",
                &[(&replay).into(), (&count).into(), (&k).into()],
                &[],
            )?
        } else {
            count
        };
        bounded_extent(op, &count, 1, max)
    }

    pub fn uses_latent_shape(&self) -> bool {
        matches!(
            self,
            Self::Flow {
                shift: FlowShift::Exponential { .. }
            }
        )
    }

    pub fn uses_history(&self) -> bool {
        matches!(
            self,
            Self::Discrete {
                solver: Solver::Pndm { .. },
                ..
            }
        )
    }

    pub fn build(self, limits: Limits, strength: Option<f64>) -> Result<Graph> {
        self.build_with_geometry(limits, strength.map(EditStrength::Fixed), None)
    }

    /// Validate explicit latent geometry before creating a schedule. The optional
    /// time IDs describe the actual decoded image with no crop.
    pub fn build_with_geometry(
        self,
        limits: Limits,
        strength: Option<EditStrength>,
        image: Option<geometry::ImageGeometry>,
    ) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let requested = g.input("steps", DataType::Int64, vec![])?;
        let latent = if self.uses_latent_shape() || image.is_some() {
            let mut dims = ["batch", "channels", "height", "width"]
                .into_iter()
                .map(|s| g.symbol(s))
                .collect::<Result<Vec<_>>>()?;
            if image.and_then(|i| i.batch.frame_limit()).is_some() {
                if self.uses_latent_shape() {
                    return Err(invalid("2D schedule shift requires image latents"));
                }
                dims[0] = 1usize.into();
                dims.insert(2, g.symbol("frames")?);
            }
            Some(g.input("latent", F, dims)?)
        } else {
            None
        };
        let (requested, time_ids) = if let (Some(profile), Some(latent)) = (image, latent.as_ref())
        {
            profile.check(&mut g, latent, &requested)?
        } else {
            (requested, None)
        };
        let overrides = if matches!(strength, Some(EditStrength::Request { .. })) {
            Some(g.input("strength", F, vec![])?)
        } else {
            None
        };
        let mut op = g.ops();
        let retry = self.uses_history();
        let max = match &self {
            Self::Flow { .. } | Self::FlowLinspace { .. } => 10000,
            Self::DpmMidpoint { alpha } => {
                // Include the clean endpoint in linspace, then discard it.
                // More steps would repeat a coordinate and give zero log distance.
                alpha.len().saturating_sub(1).min(10000)
            }
            Self::Discrete { alpha, spacing, .. } => {
                if retry && !matches!(spacing, Spacing::Leading { .. }) {
                    return Err(invalid("PNDM requires leading spacing"));
                }
                // Stride is at least one, so all steps must fit after the
                // offset. For offsets zero and one this bound is exact.
                alpha.len().saturating_sub(spacing.offset()).min(10000)
            }
        };
        if max == 0 {
            return Err(invalid("empty training grid"));
        }
        let steps = bounded_extent(&mut op, &requested, if retry { 2 } else { 1 }, max)?;
        let one = op.constant(&TensorData::from_raw(
            F,
            vec![],
            1f32.to_le_bytes().to_vec(),
        ))?;
        let request = overrides
            .map(|strength| op.cast(&steps, F).map(|n| (strength, n)))
            .transpose()?;
        let keep = match strength {
            None => steps.clone(),
            Some(EditStrength::Fixed(default) | EditStrength::Request { default }) => {
                self.retained_steps(&mut op, &steps, max, default, request.clone())?
            }
        };
        let top = op.onnx("Sub", &[(&keep).into(), Input::I64(1)], &[])?;
        // Edits truncate the sequence, but interpolation still spans the full grid.
        let mut last = (keep == steps).then(|| top.clone());
        let mut last_step = |op: &mut OpBuilder| -> Result<Value> {
            if let Some(value) = &last {
                return Ok(value.clone());
            }
            let value = op.onnx("Sub", &[(&steps).into(), Input::I64(1)], &[])?;
            last = Some(value.clone());
            Ok(value)
        };
        let retry_last = retry.then(|| last_step(&mut op)).transpose()?;
        let (times, seq) = coordinates(&mut op, &keep, &top, retry_last)?;
        let shape = op.shape(&seq)?;
        let unit = op.onnx("Expand", &[(&one).into(), (&shape).into()], &[])?;
        let (time, scale, state, estimate, sigma, source, noise) = match self {
            Self::DpmMidpoint { alpha } => {
                let (rows, count, source, noise) =
                    midpoint_rows(&mut op, &alpha, &steps, &seq, &top, unit)?;
                g.output("rows", &rows)?;
                g.output("evaluations", &count)?;
                g.output("sigma", &one)?;
                g.output("source_gain", &source)?;
                g.output("noise_gain", &noise)?;
                if let Some(ids) = time_ids {
                    g.output("time_ids", &ids)?;
                }
                return g.finish();
            }
            Self::FlowLinspace {
                shift,
                training_steps,
                time_scale,
            } => {
                if !time_scale.is_finite() || time_scale <= 0. {
                    return Err(invalid("expected positive finite flow time scale"));
                }
                if !(1..=1_000_000).contains(&training_steps) {
                    return Err(invalid("invalid flow training length"));
                }
                let shift = FlowShift::Fixed(shift).at(None)? as f32;
                let training = training_steps as f32;
                // Diffusers first shifts the training grid, then shifts the
                // inference linspace again. A single step starts at sigma 1.
                let minimum = shift / (training - 1. + shift);
                let intervals = last_step(&mut op)?;
                let divisor = op.onnx("Max", &[(&intervals).into(), Input::I64(1)], &[])?;
                let divisor = op.cast(&divisor, F)?;
                let k = op.cast(&seq, F)?;
                let fraction = op.div(&k, &divisor)?;
                let span = op.onnx("Mul", &[(&fraction).into(), Input::F32(1. - minimum)], &[])?;
                let u = op.onnx("Add", &[(&span).into(), Input::F32(minimum)], &[])?;
                let single = op.onnx("Equal", &[(&steps).into(), Input::I64(1)], &[])?;
                let u = op.onnx(
                    "Where",
                    &[(&single).into(), (&unit).into(), (&u).into()],
                    &[],
                )?;
                let s = shift_sigma(&mut op, &u, &unit, Input::F32(shift))?;
                let t = if time_scale == 1. {
                    s.clone()
                } else {
                    op.onnx("Mul", &[(&s).into(), Input::F32(time_scale)], &[])?
                };
                let next = next_sigma(&mut op, &s, &keep, &seq)?;
                let gain = op.sub(&next, &s)?;
                let noise = column(&mut op, &s, 0)?;
                let source = op.sub(&one, &noise)?;
                (t, unit.clone(), unit, gain, one, source, noise)
            }
            Self::Flow { shift } => {
                let shift = shift.build(&mut op, latent.as_ref())?;
                let n = match request {
                    Some((_, n)) => n,
                    None => op.cast(&steps, F)?,
                };
                let k = op.cast(&seq, F)?;
                let next = op.add(&k, &unit)?;
                let mut shifted = |i: &Value| -> Result<Value> {
                    let u = op.div(i, &n)?;
                    shift_sigma(&mut op, &u, &unit, (&shift).into())
                };
                let t = shifted(&next)?;
                let prev = shifted(&k)?;
                let gain = op.sub(&prev, &t)?;
                let noise = column(&mut op, &t, 0)?;
                let source = op.sub(&one, &noise)?;
                (t, unit.clone(), unit, gain, one, source, noise)
            }
            Self::Discrete {
                alpha,
                spacing: Spacing::Linspace,
                solver: Solver::Euler { prediction },
            } => {
                if alpha.iter().any(|&x| !(0.0 < x && x <= 1.0)) {
                    return Err(invalid("invalid training grid"));
                }
                let last = alpha.len() as i64 - 1;
                let values = table(&mut op, alpha.iter().map(|a| ((1. - a) / a).sqrt() as f32))?;
                // A one-point linspace selects zero. Edits keep the original
                // denominator even when only the last few rows are retained.
                let intervals = last_step(&mut op)?;
                let divisor = op.onnx("Max", &[(&intervals).into(), Input::I64(1)], &[])?;
                let top = op.onnx("Min", &[(&intervals).into(), Input::I64(1)], &[])?;
                let top = op.onnx("Mul", &[(&top).into(), Input::I64(last)], &[])?;
                let sigma = gather(&mut op, &values, &top)?;
                let (time, s) = linspace_sigma(&mut op, &values, &seq, &divisor, last)?;
                let next = next_sigma(&mut op, &s, &keep, &seq)?;
                let squared = op.mul(&s, &s)?;
                let norm = op.add(&squared, &unit)?;
                let norm = op.onnx("Sqrt", &[(&norm).into()], &[])?;
                let scale = op.div(&unit, &norm)?;
                let (state, estimate) = euler_gains(&mut op, prediction, &unit, &scale, &s, &next)?;
                (
                    time,
                    scale,
                    state,
                    estimate,
                    sigma,
                    one,
                    column(&mut op, &s, 0)?,
                )
            }
            Self::Discrete {
                alpha,
                spacing,
                solver,
            } => {
                let offset = spacing.offset();
                let euler = matches!(solver, Solver::Euler { .. });
                let trailing = spacing == Spacing::Trailing;
                let n = alpha.len() as i64;
                // Velocity DDIM rotates the signal/noise pair without dividing by
                // the signal. Only that solver admits a pure-noise endpoint.
                let velocity = matches!(
                    solver,
                    Solver::Ddim {
                        prediction: Prediction::Velocity,
                        ..
                    }
                );
                if offset >= alpha.len()
                    || alpha.iter().enumerate().any(|(i, &x)| {
                        !(0.0 < x && x <= 1.0
                            || velocity && i > 0 && i + 1 == alpha.len() && x == 0.)
                    })
                {
                    return Err(invalid(
                        "check training grid offset and cumulative alphas in (0, 1]; only velocity DDIM permits a final zero after a positive signal",
                    ));
                }
                // Trailing Euler follows adjacent points, so it needs no integer
                // training stride. DDIM uses that stride even on uneven grids.
                let (t, prior, model_t, sigma_top) = if trailing && euler {
                    let next = op.onnx("Add", &[(&seq).into(), Input::I64(1)], &[])?;
                    let t = trailing_time(&mut op, &next, n, &steps)?;
                    let prior = trailing_time(&mut op, &seq, n, &steps)?;
                    (t.clone(), prior, t, None)
                } else {
                    let stride = op.onnx("Div", &[Input::I64(n), (&steps).into()], &[])?;
                    // Larger offsets can invalidate interior step counts as the
                    // integer stride changes. Euler always gathers the full top
                    // for sigma. A DDIM or PNDM edit may only gather the suffix.
                    let stride = if !euler && strength.is_some() && offset > 1 {
                        let last = last_step(&mut op)?;
                        let top = op.mul(&last, &stride)?;
                        let valid =
                            op.onnx("Less", &[(&top).into(), Input::I64(n - offset as i64)], &[])?;
                        let guard = valid_index(&mut op, &valid)?;
                        op.add(&stride, &guard)?
                    } else {
                        stride
                    };
                    let t = if spacing == Spacing::Linspace {
                        // DDIM uses a fixed training stride for the update even
                        // when consecutive model coordinates are farther apart.
                        let intervals = last_step(&mut op)?;
                        let divisor = op.onnx("Max", &[(&intervals).into(), Input::I64(1)], &[])?;
                        rounded_ratio(&mut op, &seq, n - 1, &divisor)?
                    } else if trailing {
                        let next = op.onnx("Add", &[(&seq).into(), Input::I64(1)], &[])?;
                        trailing_time(&mut op, &next, n, &steps)?
                    } else {
                        let base = op.mul(&seq, &stride)?;
                        op.onnx("Add", &[(&base).into(), Input::I64(offset as i64)], &[])?
                    };
                    let prior = op.sub(&t, &stride)?;
                    let model_t = if retry {
                        let base = op.mul(&times, &stride)?;
                        op.onnx("Add", &[(&base).into(), Input::I64(offset as i64)], &[])?
                    } else {
                        t.clone()
                    };
                    let sigma_top = if euler {
                        let top = last_step(&mut op)?;
                        let top = op.mul(&top, &stride)?;
                        Some(op.onnx("Add", &[(&top).into(), Input::I64(offset as i64)], &[])?)
                    } else {
                        None
                    };
                    (t, prior, model_t, sigma_top)
                };
                let prev = op.onnx("Max", &[(&prior).into(), Input::I64(0)], &[])?;
                let time = op.cast(&model_t, F)?;
                if let Solver::Euler { prediction } = solver {
                    let values =
                        table(&mut op, alpha.iter().map(|a| ((1. - a) / a).sqrt() as f32))?;
                    let s = gather(&mut op, &values, &t)?;
                    let p = gather(&mut op, &values, &prev)?;
                    let end = op.onnx("Equal", &[(&seq).into(), Input::I64(0)], &[])?;
                    let p = op.onnx("Where", &[(&end).into(), Input::F32(0.), (&p).into()], &[])?;
                    let norm = table(&mut op, alpha.iter().map(|a| a.sqrt().recip() as f32))?;
                    let sigma = if let Some(top) = sigma_top {
                        gather(&mut op, &norm, &top)?
                    } else {
                        op.onnx("Gather", &[(&values).into(), Input::I64(n - 1)], &[])?
                    };
                    let norm = gather(&mut op, &norm, &t)?;
                    let scale = op.div(&unit, &norm)?;
                    let (state, estimate) =
                        euler_gains(&mut op, prediction, &unit, &scale, &s, &p)?;
                    (
                        time,
                        scale,
                        state,
                        estimate,
                        sigma,
                        one,
                        column(&mut op, &s, 0)?,
                    )
                } else {
                    let last = solver
                        .terminal_one()
                        .then(|| op.onnx("Less", &[(&prior).into(), Input::I64(0)], &[]))
                        .transpose()?;
                    let coefficients =
                        |op: &mut OpBuilder, values: Value, final_value: f32| -> Result<_> {
                            let a = gather(op, &values, &t)?;
                            let p = gather(op, &values, &prev)?;
                            let p = if let Some(last) = &last {
                                op.onnx(
                                    "Where",
                                    &[last.into(), Input::F32(final_value), (&p).into()],
                                    &[],
                                )?
                            } else {
                                p
                            };
                            Ok((a, p))
                        };
                    let signal = table(&mut op, alpha.iter().map(|a| a.sqrt() as f32))?;
                    let (a, p) = coefficients(&mut op, signal, 1.)?;
                    let noise = table(&mut op, alpha.iter().map(|a| (1. - a).sqrt() as f32))?;
                    let (s, q) = coefficients(&mut op, noise, 0.)?;
                    let (gain, delta) = if solver.prediction() == Prediction::Velocity {
                        // Rotate (sample, velocity) into (clean, noise), then
                        // mix at the previous training coordinate.
                        let pa = op.mul(&p, &a)?;
                        let qs = op.mul(&q, &s)?;
                        let qa = op.mul(&q, &a)?;
                        let ps = op.mul(&p, &s)?;
                        (op.add(&pa, &qs)?, op.sub(&qa, &ps)?)
                    } else {
                        let gain = op.div(&p, &a)?;
                        let term = op.mul(&gain, &s)?;
                        (gain, op.sub(&q, &term)?)
                    };
                    (
                        time,
                        unit,
                        gain,
                        delta,
                        one,
                        column(&mut op, &a, 0)?,
                        column(&mut op, &s, 0)?,
                    )
                }
            }
        };
        let (rows, count) = rows_and_count(&mut op, [time, scale, state, estimate])?;
        g.output("rows", &rows)?;
        g.output("evaluations", &count)?;
        g.output("sigma", &sigma)?;
        g.output("source_gain", &source)?;
        g.output("noise_gain", &noise)?;
        if let Some(ids) = time_ids {
            g.output("time_ids", &ids)?;
        }
        g.finish()
    }
}

/// Initial state for pure noise or a noised source latent.
pub fn initialize(limits: Limits, latent: [usize; 4], edit: bool) -> Result<Graph> {
    let [batch, channels, height, width] = latent;
    initialize_graph(
        limits,
        LatentShape::Spatial {
            batch,
            channels,
            height,
            width,
        },
        edit,
    )
}

/// Mix frame-major VAE latents with the noise of a single NCTHW clip.
pub fn initialize_clip(
    limits: Limits,
    [frames, channels, height, width]: [usize; 4],
) -> Result<Graph> {
    initialize_graph(
        limits,
        LatentShape::Volume {
            batch: 1,
            channels,
            frames,
            height,
            width,
        },
        true,
    )
}

fn initialize_graph(limits: Limits, shape: LatentShape, edit: bool) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let mut dims = shape.dims(&mut g, false)?;
    let clip = matches!(shape, LatentShape::Volume { .. });
    if clip {
        dims[0] = 1usize.into();
    }
    let noise = g.input("noise", F, dims.clone())?;
    let gain = g.input("noise_gain", F, vec![])?;
    let mut mixed = g.ops().mul(&noise, &gain)?;
    if edit {
        let source = g.input(
            "source",
            F,
            if clip {
                vec![dims[2], dims[1], dims[3], dims[4]]
            } else {
                dims
            },
        )?;
        let gain = g.input("source_gain", F, vec![])?;
        let x = g.ops().mul(&source, &gain)?;
        // Convert once before denoising. Addition broadcasts the singleton clip axis.
        let x = if clip {
            g.ops().transpose(&x, &[1, 0, 2, 3])?
        } else {
            x
        };
        mixed = g.ops().add(&x, &mixed)?;
    }
    g.output("mixed", &mixed)?;
    g.finish()
}

fn midpoint_rows(
    op: &mut OpBuilder<'_>,
    alpha: &[f64],
    steps: &Value,
    seq: &Value,
    top: &Value,
    unit: Value,
) -> Result<(Value, Value, Value, Value)> {
    let sigmas: Vec<_> = alpha
        .iter()
        .map(|&a| ((1. - a) / a).sqrt() as f32)
        .collect();
    if alpha.len() > 100000
        || !sigmas.iter().all(|&x| x > 0. && (x * x).is_finite())
        || !sigmas.windows(2).all(|s| s[0].ln() < s[1].ln())
    {
        return Err(invalid("expected finite, increasing DPM noise levels"));
    }
    let rank = op.onnx("Add", &[seq.into(), Input::I64(1)], &[])?;
    let idx = rounded_ratio(op, &rank, alpha.len() as i64 - 1, steps)?;
    let time = op.cast(&idx, F)?;
    let training = table(op, sigmas.into_iter())?;
    let raw = gather(op, &training, &idx)?;
    let log = op.onnx("Log", &[(&raw).into()], &[])?;
    let i = op.sub(top, seq)?;
    let next = op.onnx("Add", &[(&i).into(), Input::I64(1)], &[])?;
    let next = op.onnx("Min", &[(&next).into(), top.into()], &[])?;
    let correction = edm::midpoint_correction(op, &log, &next, &i)?;
    let active = op.onnx("Greater", &[seq.into(), Input::I64(0)], &[])?;
    let following = gather(op, &raw, &next)?;
    let following = op.onnx(
        "Where",
        &[(&active).into(), (&following).into(), Input::F32(0.)],
        &[],
    )?;
    // raw = sigma / alpha. Recover signal and noise on the unit circle.
    let norm = |op: &mut OpBuilder<'_>, x: &Value| {
        let square = op.mul(x, x)?;
        let v = op.add(&square, &unit)?;
        op.onnx("Sqrt", &[(&v).into()], &[])
    };
    let skip = norm(op, &raw)?;
    let end = norm(op, &following)?;
    let source = op.div(&unit, &skip)?;
    let noise = op.div(&raw, &skip)?;
    let gain = op.onnx("Neg", &[(&raw).into()], &[])?;
    let relative = op.div(&following, &raw)?;
    let residual = op.sub(&unit, &relative)?;
    let weight = op.div(&residual, &end)?;
    let scaled = op.mul(&relative, &skip)?;
    let ratio = op.div(&scaled, &end)?;
    let (rows, count) = rows_and_count(op, [time, unit, skip, gain, ratio, correction, weight])?;
    Ok((rows, count, column(op, &source, 0)?, column(op, &noise, 0)?))
}
