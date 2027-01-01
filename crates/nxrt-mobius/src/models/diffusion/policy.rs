//! Portable FP32 tensor policies for denoising.
//! The sampling grid supplies rows [model_time, input_scale, state_gain,
//! estimate_gain]. Each step reads the unscaled state. No sampler runs in the host.
use super::invalid;
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, Dim, Graph};

pub mod edm;
pub mod geometry;
pub mod ipndm;
pub mod schedule;
pub mod unipc;

const F: DataType = DataType::Float32;

#[derive(Clone, Copy)]
pub enum LatentShape {
    /// One denoising state per clip in NTCHW order.
    FrameMajor {
        batch: usize,
        frames: usize,
        channels: usize,
        height: usize,
        width: usize,
    },
    /// One denoising state per clip in NCTHW order.
    Volume {
        batch: usize,
        channels: usize,
        frames: usize,
        height: usize,
        width: usize,
    },
    Spatial {
        batch: usize,
        channels: usize,
        height: usize,
        width: usize,
    },
    Packed {
        batch: usize,
        sequence: usize,
        width: usize,
    },
}

// Bound extents before constructing a Range or rounding an allocation size. Reject invalid requests
// with an out-of-domain Gather instead of silently clamping the step count.
fn bounded_extent(
    op: &mut OpBuilder<'_>,
    requested: &Value,
    min: usize,
    max: usize,
) -> Result<Value> {
    let low = op.onnx("Less", &[requested.into(), Input::I64(min as i64)], &[])?;
    let high = op.onnx("Greater", &[requested.into(), Input::I64(max as i64)], &[])?;
    let bad = op.onnx("Or", &[(&low).into(), (&high).into()], &[])?;
    let idx = op.cast(&bad, DataType::Int64)?;
    let guard = op.onnx("Gather", &[Input::Ints(&[0]), (&idx).into()], &[])?;
    let safe = op.onnx(
        "Where",
        &[(&bad).into(), Input::I64(1), requested.into()],
        &[],
    )?;
    op.add(&safe, &guard)
}

// A false predicate indexes past a singleton rather than silently clipping.
fn valid_index(op: &mut OpBuilder<'_>, valid: &Value) -> Result<Value> {
    let idx = op.cast(valid, DataType::Int64)?;
    let bad = op.onnx("Sub", &[Input::I64(1), (&idx).into()], &[])?;
    op.onnx("Gather", &[Input::Ints(&[0]), (&bad).into()], &[])
}

/// Validate request guidance before choosing a batch or invoking a denoiser.
pub fn finite_guidance(limits: Limits) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let scale = g.input("guidance_scale", F, vec![])?;
    let mut op = g.ops();
    let magnitude = op.onnx("Abs", &[(&scale).into()], &[])?;
    let valid = op.onnx(
        "LessOrEqual",
        &[(&magnitude).into(), Input::F32(f32::MAX)],
        &[],
    )?;
    let guard = valid_index(&mut op, &valid)?;
    let zero = op.cast(&guard, F)?;
    let checked = op.add(&scale, &zero)?;
    g.output("scale", &checked)?;
    g.finish()
}

// A two-element value is enough to recover orientation after sampling.
// Both schedule interpolation and patch extraction use the same alignment rule.
fn patch_grid(op: &mut OpBuilder<'_>, latent: &Value) -> Result<Value> {
    let hw = op.onnx("Shape", &[latent.into()], &[("start", Attribute::Int(2))])?;
    let grid = op.onnx("Div", &[(&hw).into(), Input::I64(2)], &[])?;
    let doubled = op.add(&grid, &grid)?;
    let aligned = op.onnx("Equal", &[(&doubled).into(), (&hw).into()], &[])?;
    let positive = op.onnx("Greater", &[(&grid).into(), Input::I64(0)], &[])?;
    let valid = op.onnx("And", &[(&positive).into(), (&aligned).into()], &[])?;
    let guard = valid_index(op, &valid)?;
    op.add(&grid, &guard)
}

pub(super) fn concatenate_dims(op: &mut OpBuilder<'_>, inputs: &[Input<'_>]) -> Result<Value> {
    op.concatenate_dims(inputs)
}

impl LatentShape {
    fn patch_extents(self) -> Result<[i64; 4]> {
        self.extents(false)?;
        let Self::Spatial {
            batch,
            channels,
            height,
            width,
        } = self
        else {
            return Err(invalid("expected spatial latents for 2x2 patch geometry"));
        };
        if !height.is_multiple_of(2) || !width.is_multiple_of(2) {
            return Err(invalid("2x2 patches require even latent height and width"));
        }
        // The checked FP32 storage bound also bounds every partial product.
        Ok([
            batch as i64,
            channels as i64,
            (height / 2) as i64,
            (width / 2) as i64,
        ])
    }

    fn extents(self, duplicate: bool) -> Result<Vec<usize>> {
        let mut shape = match self {
            Self::FrameMajor {
                batch,
                frames,
                channels,
                height,
                width,
            } => vec![batch, frames, channels, height, width],
            Self::Volume {
                batch,
                channels,
                frames,
                height,
                width,
            } => vec![batch, channels, frames, height, width],
            Self::Spatial {
                batch,
                channels,
                height,
                width,
            } => vec![batch, channels, height, width],
            Self::Packed {
                batch,
                sequence,
                width,
            } => vec![batch, sequence, width],
        };
        if duplicate {
            shape[0] = shape[0]
                .checked_mul(2)
                .ok_or_else(|| invalid("guidance batch overflow"))?;
        }
        let n = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| invalid("latent size overflow"))?;
        if n == 0 || n > isize::MAX as usize / 4 {
            return Err(invalid(
                "provide positive latent extents fitting FP32 storage",
            ));
        }
        Ok(shape)
    }
    // Only the feature width belongs to the checkpoint. Reuse the same
    // symbols across all state inputs of one graph.
    fn dims(self, g: &mut GraphBuilder, duplicate: bool) -> Result<Vec<Dim>> {
        self.extents(duplicate)?;
        let batch = g.symbol("batch")?;
        Ok(match self {
            Self::FrameMajor { channels, .. } => vec![
                batch,
                g.symbol("frames")?,
                channels.into(),
                g.symbol("height")?,
                g.symbol("width")?,
            ],
            Self::Volume { channels, .. } => vec![
                batch,
                channels.into(),
                g.symbol("frames")?,
                g.symbol("height")?,
                g.symbol("width")?,
            ],
            Self::Spatial { channels, .. } => vec![
                batch,
                channels.into(),
                g.symbol("height")?,
                g.symbol("width")?,
            ],
            Self::Packed { width, .. } => vec![batch, g.symbol("sequence")?, width.into()],
        })
    }

    /// Pack each nonoverlapping 2x2 patch in channel, row, column order.
    /// The sequence visits patch rows from top to bottom and columns left to right.
    pub fn pack(self, limits: Limits) -> Result<(Self, Graph)> {
        let mut graph = GraphBuilder::new(limits);
        self.pack_into(&mut graph)?;
        Ok((self.packed()?, graph.finish()?))
    }

    pub fn packed(self) -> Result<Self> {
        let [b, c, h, w] = self.patch_extents()?;
        Ok(Self::Packed {
            batch: b as usize,
            sequence: (h * w) as usize,
            width: (c * 4) as usize,
        })
    }

    pub(super) fn pack_into(self, graph: &mut GraphBuilder) -> Result<Value> {
        let [_, c, _, _] = self.patch_extents()?;
        let dims = self.dims(graph, false)?;
        let x = graph.input("latent", F, dims)?;
        let mut op = graph.ops();
        let grid = patch_grid(&mut op, &x)?;
        let rows = op.onnx("Gather", &[(&grid).into(), Input::Ints(&[0])], &[])?;
        let cols = op.onnx("Gather", &[(&grid).into(), Input::Ints(&[1])], &[])?;
        let dims = concatenate_dims(
            &mut op,
            &[
                Input::Ints(&[0, c]),
                (&rows).into(),
                Input::Ints(&[2]),
                (&cols).into(),
                Input::Ints(&[2]),
            ],
        )?;
        let split = op.reshape(&x, &dims)?;
        let ordered = op.transpose(&split, &[0, 2, 4, 1, 3, 5])?;
        let y = op.reshape_to(&ordered, &[0, -1, c * 4])?;
        graph.output("tokens", &y)?;
        graph.output("grid", &grid)?;
        Ok(grid)
    }

    /// Restore the NCHW latent using the two patch counts produced by pack.
    pub fn unpack(self, limits: Limits) -> Result<Graph> {
        let [_, c, _, _] = self.patch_extents()?;
        let mut graph = GraphBuilder::new(limits);
        let dims = vec![
            graph.symbol("batch")?,
            graph.symbol("sequence")?,
            ((c * 4) as usize).into(),
        ];
        let x = graph.input("tokens", F, dims)?;
        let grid = graph.input("grid", DataType::Int64, vec![2.into()])?;
        let mut op = graph.ops();
        // Zero and -1 have special meanings in Reshape. Reject them explicitly.
        let positive = op.onnx("Greater", &[(&grid).into(), Input::I64(0)], &[])?;
        let guard = valid_index(&mut op, &positive)?;
        let grid = op.add(&grid, &guard)?;
        let dims = concatenate_dims(
            &mut op,
            &[Input::Ints(&[0]), (&grid).into(), Input::Ints(&[c, 2, 2])],
        )?;
        let split = op.reshape(&x, &dims)?;
        let ordered = op.transpose(&split, &[0, 3, 1, 4, 2, 5])?;
        let hw = op.add(&grid, &grid)?;
        let dims = concatenate_dims(&mut op, &[Input::Ints(&[0, c]), (&hw).into()])?;
        let y = op.reshape(&ordered, &dims)?;
        graph.output("latent", &y)?;
        graph.finish()
    }

    /// Scale and optionally duplicate the batch. A training timestep can be fractional.
    pub fn prepare(self, limits: Limits, guided: bool, dtype: DataType) -> Result<Graph> {
        self.prepare_rows(limits, guided, dtype, false, 4)
    }

    pub fn prepare_midpoint(self, limits: Limits, guided: bool) -> Result<Graph> {
        self.prepare_rows(limits, guided, F, false, 7)
    }

    /// Prepare an unscaled flow state. The grid stores normalized time,
    /// while the denoiser may embed time in training units.
    pub fn prepare_flow(self, limits: Limits, time_scale: f32) -> Result<Graph> {
        if !time_scale.is_finite() || time_scale <= 0. {
            return Err(invalid("expected positive finite flow time scale"));
        }
        self.prepare_unscaled(limits, false, F, false, time_scale)
    }

    fn prepare_unscaled(
        self,
        limits: Limits,
        guided: bool,
        dtype: DataType,
        shared: bool,
        time_scale: f32,
    ) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let dims = self.dims(&mut g, guided)?;
        let state = g.input("state", F, dims)?;
        let row = schedule_row(&mut g, 4)?;
        let mut op = g.ops();
        let mut time = column(&mut op, &row, 0)?;
        if time_scale != 1. {
            time = op.onnx("Mul", &[(&time).into(), time_scale.into()], &[])?;
        }
        let sample = op.cast(&state, check_dtype(dtype)?)?;
        prepare_batch(&mut g, &state, sample, time, guided, shared)?;
        g.finish()
    }

    /// Keep one timestep per physical frame, shared by both guidance branches.
    pub fn prepare_clip(self, limits: Limits, guided: bool, dtype: DataType) -> Result<Graph> {
        self.prepare_rows(limits, guided, dtype, true, 4)
    }

    fn prepare_rows(
        self,
        limits: Limits,
        guided: bool,
        dtype: DataType,
        shared: bool,
        width: usize,
    ) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let dims = self.dims(&mut g, guided)?;
        let state = g.input("state", F, dims)?;
        let row = schedule_row(&mut g, width)?;
        prepare_inputs(&mut g, &state, &row, guided, dtype, shared)?;
        g.finish()
    }

    /// Predictions are ordered as all negative rows then all positive rows.
    pub fn guidance(self, limits: Limits, dtype: DataType) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let dims = self.dims(&mut g, true)?;
        let pred = g.input("prediction", check_dtype(dtype)?, dims)?;
        let scale = g.input("guidance_scale", F, vec![])?;
        let mut op = g.ops();
        let p = op.cast(&pred, F)?;
        // Reshape to two equal groups so an odd row count cannot silently
        // broadcast the shorter half of a Split.
        let tail = op.onnx("Shape", &[(&p).into()], &[("start", Attribute::Int(1))])?;
        let shape = concatenate_dims(&mut op, &[Input::Ints(&[2, -1]), (&tail).into()])?;
        let pairs = op.reshape(&p, &shape)?;
        let negative = column(&mut op, &pairs, 0)?;
        let positive = column(&mut op, &pairs, 1)?;
        let diff = op.sub(&positive, &negative)?;
        let delta = op.mul(&diff, &scale)?;
        let estimate = op.add(&negative, &delta)?;
        g.output("estimate", &estimate)?;
        g.finish()
    }

    /// onnx-genai.solver-step@1. For an unguided call use the prediction dtype.
    pub fn solver(self, limits: Limits, estimate_type: DataType) -> Result<Graph> {
        self.solver_rows(limits, estimate_type, false)
    }

    fn solver_rows(
        self,
        limits: Limits,
        estimate_type: DataType,
        unit_state: bool,
    ) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let shape = self.dims(&mut g, false)?;
        let x = g.input("state", F, shape.clone())?;
        let dx = g.input("estimate", check_dtype(estimate_type)?, shape)?;
        let row = schedule_row(&mut g, 4)?;
        let mut op = g.ops();
        let state = if unit_state {
            x
        } else {
            let a = column(&mut op, &row, 2)?;
            op.mul(&x, &a)?
        };
        let b = column(&mut op, &row, 3)?;
        let estimate = op.cast(&dx, F)?;
        let update = op.mul(&estimate, &b)?;
        let next = op.add(&state, &update)?;
        g.output("next_state", &next)?;
        g.finish()
    }
    /// Adams-Bashforth prediction with a second evaluation for the initial
    /// trapezoidal correction. The caller carries the three prior estimates.
    pub fn linear_multistep(self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let dims = self.dims(&mut g, false)?;
        let step = g.input("step", DataType::Int64, vec![])?;
        let state = g.input("state", F, dims.clone())?;
        let initial = g.input("initial", F, dims.clone())?;
        let estimate = g.input("estimate", F, dims.clone())?;
        let h1 = g.input("previous", F, dims.clone())?;
        let h2 = g.input("older", F, dims.clone())?;
        let h3 = g.input("oldest", F, dims)?;
        let mut op = g.ops();
        let corrected = extrapolate(&mut op, &step, &estimate, [&h1, &h2, &h3], true)?;
        let retry = op.onnx("Equal", &[(&step).into(), Input::I64(1)], &[])?;
        let base = op.onnx(
            "Where",
            &[(&retry).into(), (&initial).into(), (&state).into()],
            &[],
        )?;
        // The correction is not an independent history entry. At this point
        // older slots are still masked by zero coefficients.
        let newest = op.onnx(
            "Where",
            &[(&retry).into(), (&h1).into(), (&estimate).into()],
            &[],
        )?;
        g.output("base", &base)?;
        g.output("corrected", &corrected)?;
        g.output("newest", &newest)?;
        g.finish()
    }
}

// PNDM evaluates a trapezoidal correction after the first prediction.
// IPNDM advances directly to second order on the transformed estimates.
fn extrapolate(
    op: &mut OpBuilder<'_>,
    step: &Value,
    estimate: &Value,
    history: [&Value; 3],
    retry: bool,
) -> Result<Value> {
    let mut coefficients: Vec<[f32; 4]> = vec![
        [1., 0., 0., 0.],
        [1.5, -0.5, 0., 0.],
        [23. / 12., -16. / 12., 5. / 12., 0.],
        [55. / 24., -59. / 24., 37. / 24., -9. / 24.],
    ];
    if retry {
        coefficients.insert(1, [0.5, 0.5, 0., 0.]);
    }
    let n = coefficients.len();
    let table = op.constant(&nxrt_ir::TensorData::from_raw(
        F,
        vec![n, 4],
        coefficients
            .into_iter()
            .flatten()
            .flat_map(f32::to_le_bytes)
            .collect(),
    ))?;
    let phase = op.onnx("Min", &[step.into(), Input::I64(n as i64 - 1)], &[])?;
    let row = op.onnx("Gather", &[(&table).into(), (&phase).into()], &[])?;
    let gain = column(op, &row, 0)?;
    let mut corrected = op.mul(estimate, &gain)?;
    for (idx, prior) in (1..=3).zip(history) {
        let gain = column(op, &row, idx)?;
        let term = op.mul(prior, &gain)?;
        corrected = op.add(&corrected, &term)?;
    }
    Ok(corrected)
}

fn check_dtype(dtype: DataType) -> Result<DataType> {
    if matches!(
        dtype,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32
    ) {
        Ok(dtype)
    } else {
        Err(invalid("expected floating denoiser precision"))
    }
}

// Classifier-free guidance places the negative group before the positive one.
fn cfg_rows(op: &mut OpBuilder<'_>, scale: &Value, prompts: Input<'_>) -> Result<(Value, Value)> {
    let enabled = op.onnx("Greater", &[scale.into(), Input::F32(1.)], &[])?;
    let indices = prompt_indices(op, &enabled, prompts)?;
    Ok((enabled, indices))
}

fn prompt_indices(op: &mut OpBuilder<'_>, paired: &Value, prompts: Input<'_>) -> Result<Value> {
    let offset = op.onnx("Where", &[paired.into(), Input::I64(0), prompts], &[])?;
    let end = match prompts {
        Input::Value(count) => op.memo_value(count, b"cfg.paired_rows".to_vec(), |op| {
            op.add(count, count)
        })?,
        _ => op.onnx("Add", &[prompts, prompts], &[])?,
    };
    op.onnx(
        "Range",
        &[(&offset).into(), (&end).into(), Input::I64(1)],
        &[],
    )
}

/// Use one shared class or one per image. The final embedding row is
/// reserved for unconditional guidance and cannot be requested as a class.
pub fn label_groups(limits: Limits, classes: usize) -> Result<Graph> {
    let null = i64::try_from(classes).map_err(|_| invalid("class count overflow"))?;
    if null == 0 {
        return Err(invalid("expected at least one class"));
    }
    let mut g = GraphBuilder::new(limits);
    let n = g.symbol("label_count")?;
    let labels = g.input("labels", DataType::Int64, vec![n])?;
    let batch = g.input("batch", DataType::Int64, vec![])?;
    let scale = g.input("scale", F, vec![])?;
    let mut op = g.ops();
    let shape = op.shape(&labels)?;
    let count = column(&mut op, &shape, 0)?;
    let shared = op.onnx("Equal", &[(&count).into(), Input::I64(1)], &[])?;
    let exact = op.onnx("Equal", &[(&count).into(), (&batch).into()], &[])?;
    let valid = op.onnx("Or", &[(&shared).into(), (&exact).into()], &[])?;
    let guard = valid_index(&mut op, &valid)?;
    let batch = op.add(&batch, &guard)?;
    let labels = bounded_extent(&mut op, &labels, 0, classes - 1)?;
    let (enabled, indices) = cfg_rows(&mut op, &scale, (&batch).into())?;
    // The positive suffix starts at batch. Both legal label counts divide
    // batch, so indexing cyclically also handles a shared class.
    let rows = op.onnx("Mod", &[(&indices).into(), (&count).into()], &[])?;
    let positive = op.onnx("Gather", &[(&labels).into(), (&rows).into()], &[])?;
    let negative = op.onnx("Less", &[(&indices).into(), (&batch).into()], &[])?;
    let active = op.onnx(
        "Where",
        &[(&negative).into(), Input::I64(null), (&positive).into()],
        &[],
    )?;
    g.output("enabled", &enabled)?;
    g.output("active", &active)?;
    g.finish()
}

/// Select one positive row or both negative-first rows before running
/// independent encoders. Each input may use a different sequence length.
pub fn caption_groups(limits: Limits, inputs: &[(&str, usize)]) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let scale = g.input("scale", F, vec![])?;
    let (enabled, indices) = cfg_rows(&mut g.ops(), &scale, Input::I64(1))?;
    g.output("enabled", &enabled)?;
    for &(name, len) in inputs {
        let ids = g.input(name, DataType::Int64, vec![2usize.into(), len.into()])?;
        let active = g
            .ops()
            .onnx("Gather", &[(&ids).into(), (&indices).into()], &[])?;
        g.output(&format!("active_{name}"), &active)?;
    }
    g.finish()
}

/// Map independent encoder rows to a consecutive group of images per row.
pub fn conditioning_rows(
    op: &mut OpBuilder<'_>,
    source: &Value,
    stride: Input<'_>,
) -> Result<Value> {
    let size = op.shape(source)?;
    let count = column(op, &size, 0)?;
    let rows = op.onnx("Mul", &[(&count).into(), stride], &[])?;
    let positions = op.onnx(
        "Range",
        &[Input::I64(0), (&rows).into(), Input::I64(1)],
        &[],
    )?;
    op.onnx("Div", &[(&positions).into(), stride], &[])
}

/// Select active rows from paired token and global contexts before sampling.
pub fn select_context(limits: Limits) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let n = g.symbol("groups")?;
    let indices = g.input("indices", DataType::Int64, vec![n])?;
    for (name, out) in [("context", "text"), ("global", "timing")] {
        let rows = g.symbol(&format!("{name}_rows"))?;
        let width = g.symbol(&format!("{name}_width"))?;
        let pair = g.input(name, F, vec![2.into(), rows, width])?;
        let selected = g
            .ops()
            .onnx("Gather", &[(&pair).into(), (&indices).into()], &[])?;
        g.output(out, &selected)?;
    }
    g.finish()
}

// Resolve the batch before drawing noise and validate it against supplied noise
// before encoding text. A single prompt pair is independent of the image count.
fn prompt_rows(g: &mut GraphBuilder, dual_encoder: bool) -> Result<(Value, Option<Value>)> {
    let rows = g.symbol("rows")?;
    let seq = g.symbol("tokens")?;
    let ids = g.input("ids", DataType::Int64, vec![rows, seq])?;
    let second = dual_encoder
        .then(|| g.input("ids_2", DataType::Int64, vec![rows, seq]))
        .transpose()?;
    Ok((ids, second))
}

fn prompt_batch(
    op: &mut OpBuilder<'_>,
    layout: geometry::PromptLayout,
    ids: &Value,
    second: Option<&Value>,
    batch: &Value,
    supplied: Option<&Value>,
) -> Result<(Value, Value)> {
    let shape = op.shape(ids)?;
    let count = column(op, &shape, 0)?;
    let shared = op.onnx(
        "Equal",
        &[(&count).into(), Input::I64(layout.groups() as i64)],
        &[],
    )?;
    let mut valid = op.onnx("Greater", &[(&count).into(), Input::I64(0)], &[])?;
    let images = match layout {
        geometry::PromptLayout::Positive => count.clone(),
        geometry::PromptLayout::NegativeFirst => {
            let half = op.onnx("Div", &[(&count).into(), Input::I64(2)], &[])?;
            let restored = op.add(&half, &half)?;
            let even = op.onnx("Equal", &[(&count).into(), (&restored).into()], &[])?;
            valid = op.onnx("And", &[(&valid).into(), (&even).into()], &[])?;
            half
        }
    };
    if let Some(other) = second {
        let shape = op.shape(other)?;
        let n = column(op, &shape, 0)?;
        let same = op.onnx("Equal", &[(&n).into(), (&count).into()], &[])?;
        valid = op.onnx("And", &[(&valid).into(), (&same).into()], &[])?;
    }
    let resolved = if let Some(supplied) = supplied {
        let keep = op.onnx("Or", &[supplied.into(), (&shared).into()], &[])?;
        op.onnx(
            "Where",
            &[(&keep).into(), batch.into(), (&images).into()],
            &[],
        )?
    } else {
        batch.clone()
    };
    let matches = op.onnx("Equal", &[(&resolved).into(), (&images).into()], &[])?;
    let fits = op.onnx("Or", &[(&shared).into(), (&matches).into()], &[])?;
    let valid = op.onnx("And", &[(&valid).into(), (&fits).into()], &[])?;
    let guard = valid_index(op, &valid)?;
    Ok((op.add(&resolved, &guard)?, shared))
}

/// Select the positive suffix or both prompt groups before either text tower runs.
/// Encode shared prompts once per active group. Gather the tower outputs with
/// `conditioning_rows` to restore image order before the denoising loop.
pub fn guidance_rows(
    limits: Limits,
    dual_encoder: bool,
    layout: geometry::PromptLayout,
) -> Result<Graph> {
    build_guidance_rows(limits, dual_encoder, layout, false)
}

/// Use with mask_negative_conditioning when omitted negative prompts mean
/// zero features. An explicitly supplied empty string still runs both groups.
pub fn optional_negative_rows(limits: Limits, dual_encoder: bool) -> Result<Graph> {
    build_guidance_rows(
        limits,
        dual_encoder,
        geometry::PromptLayout::NegativeFirst,
        true,
    )
}

fn build_guidance_rows(
    limits: Limits,
    dual_encoder: bool,
    layout: geometry::PromptLayout,
    zero_omitted: bool,
) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let batch = g.input("batch", DataType::Int64, vec![])?;
    let (ids, second) = prompt_rows(&mut g, dual_encoder)?;
    let (batch, shared) = prompt_batch(&mut g.ops(), layout, &ids, second.as_ref(), &batch, None)?;
    let stride = g.ops().onnx(
        "Where",
        &[(&shared).into(), (&batch).into(), Input::I64(1)],
        &[],
    )?;
    let prompts = g.ops().div(&batch, &stride)?;
    let (indices, paired) = match layout {
        geometry::PromptLayout::Positive => (
            g.ops().onnx(
                "Range",
                &[Input::I64(0), (&prompts).into(), Input::I64(1)],
                &[],
            )?,
            None,
        ),
        geometry::PromptLayout::NegativeFirst => {
            let scale = g.input("scale", F, vec![])?;
            let (enabled, indices) = cfg_rows(&mut g.ops(), &scale, (&prompts).into())?;
            g.output("enabled", &enabled)?;
            (indices, zero_omitted.then_some(enabled))
        }
    };
    let mut op = g.ops();
    let mapping = conditioning_rows(&mut op, &indices, (&stride).into())?;
    // Guidance still needs both groups even when only positive rows enter
    // the towers. Reuse those rows as placeholders until the join zeros
    // the negative group. Keep the original geometry for the denoiser.
    let (indices, mapping) = if let Some(paired) = paired {
        let present = g.input("negative_present", DataType::Bool, vec![])?;
        let mut op = g.ops();
        let encode_pair = op.onnx("And", &[(&present).into(), (&paired).into()], &[])?;
        let indices = prompt_indices(&mut op, &encode_pair, (&prompts).into())?;
        let size = op.shape(&indices)?;
        let count = column(&mut op, &size, 0)?;
        let mapping = op.onnx("Mod", &[(&mapping).into(), (&count).into()], &[])?;
        (indices, mapping)
    } else {
        (indices, mapping)
    };
    g.output("conditioning_rows", &mapping)?;
    let mut op = g.ops();
    let tokens = op.onnx("Gather", &[(&ids).into(), (&indices).into()], &[])?;
    let shape = op.shape(&tokens)?;
    let mask = op.onnx("Expand", &[Input::I64(1), (&shape).into()], &[])?;

    g.output("tokens", &tokens)?;
    g.output("attention", &mask)?;
    if let Some(second) = second {
        let time_ids = g.input("time_ids", F, vec![1usize.into(), 6usize.into()])?;
        let mut op = g.ops();
        let tokens = op.onnx("Gather", &[(&second).into(), (&indices).into()], &[])?;
        let size = op.shape(&mapping)?;
        let dims = concatenate_dims(&mut op, &[(&size).into(), Input::Ints(&[6])])?;
        let geometry = op.onnx("Expand", &[(&time_ids).into(), (&dims).into()], &[])?;
        g.output("tokens_2", &tokens)?;
        g.output("geometry", &geometry)?;
    }
    g.finish()
}

/// Preserve the last batch of positive rows, including when it is the only group.
pub fn mask_negative_conditioning(
    op: &mut OpBuilder<'_>,
    present: &Value,
    context: &Value,
    pooled: &Value,
    batch: &Value,
) -> Result<(Value, Value)> {
    let shape = op.onnx("Shape", &[context.into()], &[])?;
    let rows = column(op, &shape, 0)?;
    let start = op.sub(&rows, batch)?;
    let indices = op.onnx(
        "Range",
        &[Input::I64(0), (&rows).into(), Input::I64(1)],
        &[],
    )?;
    let positive = op.onnx("GreaterOrEqual", &[(&indices).into(), (&start).into()], &[])?;
    let keep = op.onnx("Or", &[present.into(), (&positive).into()], &[])?;
    let mut mask = |tensor: &Value, shape: &[i64]| -> Result<Value> {
        let keep = op.reshape_to(&keep, shape)?;
        op.onnx(
            "Where",
            &[(&keep).into(), tensor.into(), Input::F32(0.)],
            &[],
        )
    };
    Ok((mask(context, &[-1, 1, 1])?, mask(pooled, &[-1, 1])?))
}

/// Prepare an unmasked text tower and optional per-row distilled guidance.
/// Explicit token matrices determine their own width. For a right-padded
/// tokenizer, truncate to the requested width while keeping the trailing EOS.
pub fn flow_text(
    limits: Limits,
    capacity: usize,
    terminal: Option<i64>,
    guidance: bool,
) -> Result<Graph> {
    prepare_text(limits, capacity, terminal, TextLayout::Flow { guidance })
}

/// Truncate right-padded captions after selecting the active prompt rows.
/// Some towers attend to padding, others require a non-padding mask.
pub fn caption_text(
    limits: Limits,
    capacity: usize,
    eos: i64,
    mask_padding: bool,
) -> Result<Graph> {
    prepare_text(
        limits,
        capacity,
        Some(eos),
        TextLayout::Caption { mask_padding },
    )
}

/// Trim only columns masked for every row. Keep absolute positions intact,
/// including internal padding, and bound the number of encoder shapes.
pub fn masked_caption_prefix(limits: Limits, capacity: usize) -> Result<Graph> {
    if !(2..=i32::MAX as usize).contains(&capacity) {
        return Err(invalid("invalid caption capacity"));
    }
    let mut g = GraphBuilder::new(limits);
    let batch = g.symbol("batch")?;
    let ids = g.input("input_ids", DataType::Int64, vec![batch, capacity.into()])?;
    let mut op = g.ops();
    let length = Input::I64(capacity as i64);
    let positions = op.onnx("Range", &[Input::I64(0), length, Input::I64(1)], &[])?;
    let (ids, mask) = trim_caption(&mut op, &ids, &positions, length)?;
    g.output("tokens", &ids)?;
    g.output("mask", &mask)?;
    g.finish()
}

/// Apply the requested length and EOS first. Only use this when both the
/// encoder and the consumer ignore masked trailing positions.
pub fn compact_caption_text(limits: Limits, capacity: usize, eos: i64) -> Result<Graph> {
    prepare_text(limits, capacity, Some(eos), TextLayout::CompactCaption)
}

fn trim_caption(
    op: &mut OpBuilder<'_>,
    ids: &Value,
    positions: &Value,
    length: Input<'_>,
) -> Result<(Value, Value)> {
    let mask = caption_mask(op, ids)?;
    let visible = op.mul(&mask, positions)?;
    let last = op.onnx(
        "ReduceMax",
        &[(&visible).into()],
        &[("keepdims", Attribute::Int(0))],
    )?;
    // A zero-based last index makes even a fully masked batch nonempty.
    let blocks = op.onnx("Div", &[(&last).into(), Input::I64(32)], &[])?;
    let blocks = op.onnx("Add", &[(&blocks).into(), Input::I64(1)], &[])?;
    let extent = op.onnx("Mul", &[(&blocks).into(), Input::I64(32)], &[])?;
    let extent = op.onnx("Min", &[(&extent).into(), length], &[])?;
    let end = op.reshape_to(&extent, &[1])?;
    let mut trim = |v: &Value| {
        op.onnx(
            "Slice",
            &[
                v.into(),
                Input::Ints(&[0]),
                (&end).into(),
                Input::Ints(&[1]),
            ],
            &[],
        )
    };
    Ok((trim(ids)?, trim(&mask)?))
}

/// Restore the fixed cross-attention extent after masked text encoding.
pub fn restore_caption(limits: Limits, [batch, capacity, width]: [usize; 3]) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let tokens = g.symbol("active_tokens")?;
    let caption = g.input("caption", F, vec![batch.into(), tokens, width.into()])?;
    let mask = g.input("mask", DataType::Int64, vec![batch.into(), tokens])?;
    let mut op = g.ops();
    let shape = op.shape(&mask)?;
    let length = column(&mut op, &shape, 1)?;
    let capacity = i64::try_from(capacity).map_err(|_| invalid("caption length overflow"))?;
    let pad = op.onnx("Sub", &[Input::I64(capacity), (&length).into()], &[])?;
    let pad = op.reshape_to(&pad, &[1])?;
    let pads = concatenate_dims(
        &mut op,
        &[Input::Ints(&[0, 0, 0, 0]), (&pad).into(), Input::Ints(&[0])],
    )?;
    let mask = op.cast(&mask, F)?;
    let mask = op.onnx("Unsqueeze", &[(&mask).into(), Input::Ints(&[-1])], &[])?;
    let hidden = op.mul(&mask, &caption)?;
    let hidden = op.onnx("Pad", &[(&hidden).into(), (&pads).into()], &[])?;
    g.output("hidden", &hidden)?;
    g.finish()
}

enum TextLayout {
    Flow { guidance: bool },
    Caption { mask_padding: bool },
    CompactCaption,
}

fn prepare_text(
    limits: Limits,
    capacity: usize,
    terminal: Option<i64>,
    layout: TextLayout,
) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let batch = g.symbol("batch")?;
    let tokens = g.symbol("tokens")?;
    let ids = g.input("input_ids", DataType::Int64, vec![batch, tokens])?;
    let (selected, mask, length) = prepare_tokens(&mut g, &ids, capacity, terminal, &layout)?;
    if matches!(layout, TextLayout::Flow { guidance: true }) {
        expand_guidance(&mut g, &ids)?;
    }
    g.output("tokens", &selected)?;
    g.output("mask", &mask)?;
    if matches!(layout, TextLayout::Flow { .. }) {
        g.output("text_length", &length)?;
    }
    g.finish()
}

fn caption_mask(op: &mut OpBuilder<'_>, ids: &Value) -> Result<Value> {
    let visible = op.onnx("Greater", &[ids.into(), Input::I64(0)], &[])?;
    op.cast(&visible, DataType::Int64)
}

fn prepare_tokens(
    g: &mut GraphBuilder,
    ids: &Value,
    capacity: usize,
    terminal: Option<i64>,
    layout: &TextLayout,
) -> Result<(Value, Value, Value)> {
    let shape = g.ops().shape(ids)?;
    let width = column(&mut g.ops(), &shape, 1)?;
    let length = if terminal.is_some() {
        g.input("length", DataType::Int64, vec![])?
    } else {
        width.clone()
    };
    let mut op = g.ops();
    let cap = i64::try_from(capacity).map_err(|_| invalid("text capacity overflow"))?;
    let minimum = match layout {
        TextLayout::Flow { .. } => 1,
        TextLayout::Caption { .. } | TextLayout::CompactCaption => 2,
    };
    let positive = op.onnx(
        "GreaterOrEqual",
        &[(&length).into(), Input::I64(minimum)],
        &[],
    )?;
    let within = op.onnx("LessOrEqual", &[(&length).into(), Input::I64(cap)], &[])?;
    let fits = op.onnx("LessOrEqual", &[(&length).into(), (&width).into()], &[])?;
    let valid = op.onnx("And", &[(&positive).into(), (&within).into()], &[])?;
    let valid = op.onnx("And", &[(&valid).into(), (&fits).into()], &[])?;
    let guard = valid_index(&mut op, &valid)?;
    let length = op.add(&length, &guard)?;
    let end = op.reshape_to(&length, &[1])?;
    let selected = op.onnx(
        "Slice",
        &[
            ids.into(),
            Input::Ints(&[0]),
            (&end).into(),
            Input::Ints(&[1]),
        ],
        &[],
    )?;
    let selected = if let Some(eos) = terminal {
        let last = op.onnx("Sub", &[(&end).into(), Input::I64(1)], &[])?;
        let suffix = op.onnx(
            "Slice",
            &[
                ids.into(),
                (&last).into(),
                Input::Ints(&[i64::MAX]),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let terminal = op.onnx("Equal", &[(&suffix).into(), Input::I64(eos)], &[])?;
        let terminal = op.cast(&terminal, DataType::Int64)?;
        let clipped = op.onnx("ReduceMax", &[(&terminal).into(), Input::Ints(&[1])], &[])?;
        let clipped = op.cast(&clipped, DataType::Bool)?;
        let positions = op.onnx(
            "Range",
            &[Input::I64(0), (&length).into(), Input::I64(1)],
            &[],
        )?;
        let boundary = op.onnx("Equal", &[(&positions).into(), (&last).into()], &[])?;
        let replace = op.onnx("And", &[(&boundary).into(), (&clipped).into()], &[])?;
        let selected = op.onnx(
            "Where",
            &[(&replace).into(), Input::I64(eos), (&selected).into()],
            &[],
        )?;
        if matches!(layout, TextLayout::CompactCaption) {
            let (selected, mask) = trim_caption(&mut op, &selected, &positions, (&length).into())?;
            return Ok((selected, mask, length));
        }
        selected
    } else {
        selected
    };
    let mask = if matches!(layout, TextLayout::Caption { mask_padding: true }) {
        caption_mask(&mut op, &selected)?
    } else {
        let dims = op.shape(&selected)?;
        op.onnx("Expand", &[Input::I64(1), (&dims).into()], &[])?
    };
    Ok((selected, mask, length))
}

fn expand_guidance(g: &mut GraphBuilder, ids: &Value) -> Result<()> {
    let scale = g.input("guidance_scale", F, vec![])?;
    let mut op = g.ops();
    let shape = op.onnx("Shape", &[ids.into()], &[("end", Attribute::Int(1))])?;
    let values = op.onnx("Expand", &[(&scale).into(), (&shape).into()], &[])?;
    g.output("guidance", &values)
}

/// Pick evenly spaced latent rows, including both ends of the clip.
/// Build the mapping before denoising so invalid counts fail before any denoiser call.
/// A batched spatial decoder also requests a bounded number of frames per invocation.
pub fn frame_selection(limits: Limits, capacity: usize, batched: bool) -> Result<Graph> {
    // The rounded numerator is at most (capacity - 1)^2 + capacity / 2.
    if capacity == 0 || capacity > i32::MAX as usize {
        return Err(invalid("invalid video frame capacity"));
    }
    let mut g = GraphBuilder::new(limits);
    let frames = g.input("frames", DataType::Int64, vec![])?;
    let count = g.input("count", DataType::Int64, vec![])?;
    let present = g.input("present", DataType::Bool, vec![])?;
    let batch = batched
        .then(|| g.input("decode_batch_size", DataType::Int64, vec![]))
        .transpose()?;
    let mut op = g.ops();
    let frames = bounded_extent(&mut op, &frames, 1, capacity)?;
    let count = bounded_extent(&mut op, &count, 1, capacity)?;
    let fits = op.onnx("LessOrEqual", &[(&count).into(), (&frames).into()], &[])?;
    // A single-frame clip can pass through when selection was omitted.
    let one = op.onnx("Equal", &[(&count).into(), Input::I64(1)], &[])?;
    let bad = op.onnx("And", &[(&one).into(), (&present).into()], &[])?;
    let valid = op.onnx("Not", &[(&bad).into()], &[])?;
    let valid = op.onnx("And", &[(&fits).into(), (&valid).into()], &[])?;
    let guard = valid_index(&mut op, &valid)?;
    let count = op.add(&count, &guard)?;
    let positions = op.onnx(
        "Range",
        &[Input::I64(0), (&count).into(), Input::I64(1)],
        &[],
    )?;
    let span = op.onnx("Sub", &[(&frames).into(), Input::I64(1)], &[])?;
    let intervals = op.onnx("Sub", &[(&count).into(), Input::I64(1)], &[])?;
    let intervals = op.onnx("Max", &[(&intervals).into(), Input::I64(1)], &[])?;
    let half = op.onnx("Div", &[(&intervals).into(), Input::I64(2)], &[])?;
    let scaled = op.mul(&positions, &span)?;
    let rounded = op.add(&scaled, &half)?;
    let indices = op.div(&rounded, &intervals)?;
    let subset = op.onnx("Less", &[(&count).into(), (&frames).into()], &[])?;
    let iterations = if let Some(batch) = batch {
        let batch = bounded_extent(&mut op, &batch, 1, capacity)?;
        // Both values are positive and bounded by i32::MAX.
        let total = op.add(&count, &batch)?;
        let rounded = op.onnx("Sub", &[(&total).into(), Input::I64(1)], &[])?;
        op.div(&rounded, &batch)?
    } else {
        count
    };
    g.output("subset", &subset)?;
    g.output("selected", &indices)?;
    g.output("iterations", &iterations)?;
    g.finish()
}

/// Keep only requested NCTHW time slices before framewise decode.
pub fn latent_frames(limits: Limits, channels: usize) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let dims = vec![
        1usize.into(),
        channels.into(),
        g.symbol("frames")?,
        g.symbol("height")?,
        g.symbol("width")?,
    ];
    let latent = g.input("latent", F, dims)?;
    let length = g.symbol("length")?;
    let selected = g.input("selected", DataType::Int64, vec![length])?;
    let frames = g.ops().onnx(
        "Gather",
        &[(&latent).into(), (&selected).into()],
        &[("axis", Attribute::Int(2))],
    )?;
    g.output("frames", &frames)?;
    g.finish()
}

/// Gather a batch of selected NCHW frames. Never pad the last batch.
pub fn latent_rows(limits: Limits, channels: usize) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let dims = vec![
        g.symbol("rows")?,
        channels.into(),
        g.symbol("height")?,
        g.symbol("width")?,
    ];
    let latent = g.input("latent", F, dims)?;
    let index = g.input("index", DataType::Int64, vec![])?;
    let length = g.symbol("length")?;
    let selected = g.input("selected", DataType::Int64, vec![length])?;
    let batch = g.input("decode_batch_size", DataType::Int64, vec![])?;
    let mut op = g.ops();
    let start = op.mul(&index, &batch)?;
    let stop = op.add(&start, &batch)?;
    // Slice clips the final end to the number of selected frames.
    let start = op.reshape_to(&start, &[1])?;
    let stop = op.reshape_to(&stop, &[1])?;
    let indices = op.onnx(
        "Slice",
        &[(&selected).into(), (&start).into(), (&stop).into()],
        &[],
    )?;
    let row = op.onnx("Gather", &[(&latent).into(), (&indices).into()], &[])?;
    g.output("row", &row)?;
    g.finish()
}

fn prepare_inputs(
    g: &mut GraphBuilder,
    state: &Value,
    row: &Value,
    guided: bool,
    dtype: DataType,
    shared: bool,
) -> Result<()> {
    let mut op = g.ops();
    let t = column(&mut op, row, 0)?;
    let scale = column(&mut op, row, 1)?;
    let scaled = op.mul(state, &scale)?;
    let sample = op.cast(&scaled, check_dtype(dtype)?)?;
    prepare_batch(g, state, sample, t, guided, shared)
}

fn prepare_batch(
    g: &mut GraphBuilder,
    state: &Value,
    sample: Value,
    t: Value,
    guided: bool,
    shared: bool,
) -> Result<()> {
    let mut op = g.ops();
    let x = if guided {
        op.onnx(
            "Concat",
            &[(&sample).into(), (&sample).into()],
            &[("axis", Attribute::Int(0))],
        )?
    } else {
        sample
    };
    let timeline = if shared { state } else { &x };
    let rows = op.shape_span(timeline, 0..1)?;
    let time = op.onnx("Expand", &[(&t).into(), (&rows).into()], &[])?;
    g.output("sample", &x)?;
    g.output("timestep", &time)?;
    Ok(())
}

fn schedule_row(g: &mut GraphBuilder, width: usize) -> Result<Value> {
    let n = g.symbol("steps")?;
    let step = g.input("step", DataType::Int64, vec![])?;
    let table = g.input("schedule", F, vec![n, width.into()])?;
    g.ops()
        .onnx("Gather", &[(&table).into(), (&step).into()], &[])
}
fn column(op: &mut OpBuilder<'_>, row: &Value, index: i64) -> Result<Value> {
    op.onnx("Gather", &[row.into(), Input::I64(index)], &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_session::{InferenceSession, Tensor};
    use std::sync::Arc;
    const LIMITS: Limits = Limits {
        max_nodes: 32,
        max_inline_bytes: 256,
    };
    pub(super) fn session(g: Graph) -> InferenceSession {
        InferenceSession::builder()
            .model_graph(g, Arc::new(nxrt_loader::WeightStore::new()))
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap()
    }
    #[test]
    fn discrete_midpoint_matches_diffusers_and_restarts_after_edit() {
        let limits = Limits {
            max_nodes: 256,
            max_inline_bytes: 65536,
        };
        let shape = LatentShape::Spatial {
            batch: 1,
            channels: 1,
            height: 1,
            width: 1,
        };
        let mut update = session(edm::discrete_update(shape, limits).unwrap());
        let mut prepare = session(shape.prepare_midpoint(limits, false).unwrap());
        let sample = |v| Tensor::from_f32(&[1, 1, 1, 1], &[v]).unwrap();
        // Diffusers 0.35.2, linear betas and epsilon = .31 x + .00012 t.
        // The final case starts from the last three rows of a seven-step grid.
        for (n, edit, times, expected) in [
            (1, None, vec![999], vec![6.111281]),
            (2, None, vec![999, 500], vec![1.8881543, 4.547664]),
            (
                4,
                None,
                vec![999, 749, 500, 250],
                vec![0.5446044, 1.5334293, 2.7419407, 2.9541242],
            ),
            (
                7,
                Some(0.5),
                vec![428, 285, 143],
                vec![0.2890404, 0.321644, 0.3010603],
            ),
        ] {
            let mut power = 1.;
            let alpha = (0..1000)
                .map(|j| {
                    power *= 1. - (0.0001 + 0.0199 * j as f64 / 999.);
                    power
                })
                .collect();
            let mut grid = session(
                schedule::Grid::DpmMidpoint { alpha }
                    .build(limits, edit)
                    .unwrap(),
            );
            let run = |grid: &mut InferenceSession, n| {
                grid.run(&[("steps", &Tensor::from_i64(&[], &[n]).unwrap())])
                    .ok()
            };
            assert!(run(&mut grid, 1000).is_none());
            let outputs = run(&mut grid, n).unwrap();
            assert_eq!(outputs[1].to_vec_i64(), [times.len() as i64]);
            let rows = &outputs[0];
            let mut state = sample(0.23);
            let mut previous = sample(0.23);
            for (i, (t, target)) in times.into_iter().zip(expected).enumerate() {
                let step = Tensor::from_i64(&[], &[i as i64]).unwrap();
                let point = prepare
                    .run(&[("state", &state), ("step", &step), ("schedule", rows)])
                    .unwrap();
                assert_eq!(point[1].to_vec_f32(), [t as f32]);
                let prediction = sample(0.31 * point[0].to_vec_f32()[0] + 0.00012 * t as f32);
                [state, previous] = update
                    .run(&[
                        ("state", &state),
                        ("step", &step),
                        ("schedule", rows),
                        ("prediction", &prediction),
                        ("previous", &previous),
                    ])
                    .unwrap()
                    .try_into()
                    .ok()
                    .unwrap();
                let actual = state.to_vec_f32()[0];
                assert!(
                    (actual - target).abs() < 2e-5 * (1. + actual.abs()),
                    "{n}/{i}: {actual} vs {target}"
                );
            }
        }
    }
    #[test]
    fn cosine_sde_uses_angular_time_and_terminal_zero_noise() {
        let schedule = edm::Schedule {
            solver: edm::Solver::CosineSde,
            min: 0.25,
            max: 4.,
            data: 1.,
            spacing: edm::Spacing::Exponential,
            velocity: true,
        };
        let limits = Limits {
            max_nodes: 128,
            max_inline_bytes: 1024,
        };
        let mut grid = session(schedule.grid([1, 1, 1], limits).unwrap());
        let steps = Tensor::from_i64(&[], &[3]).unwrap();
        let noise = Tensor::from_f32(&[1, 1, 1], &[1.]).unwrap();
        let outputs = grid.run(&[("steps", &steps), ("noise", &noise)]).unwrap();
        let rows = outputs[0].to_vec_f32();
        assert_eq!(rows.len(), 21);
        // Sigmas 4, 1, 1/4, 0. For the middle step the retained
        // coefficient is 1/16, and the innovation has variance 15/256.
        let middle = &rows[7..14];
        let unit = std::f32::consts::FRAC_1_SQRT_2;
        for (got, want) in
            middle
                .iter()
                .zip([0.5, unit, 0.5, -unit, 0.0625, 0.5, 15_f32.sqrt() / 16.])
        {
            assert!((got - want).abs() < 2e-6, "{got} != {want}");
        }
        assert_eq!(rows[5], 0.);
        assert_eq!(&rows[18..], &[0., 0., 0.]);
    }

    #[test]
    fn edm_midpoint_matches_diffusers_across_requests() {
        use edm::{Schedule, Spacing};
        let limits = Limits {
            max_nodes: 128,
            max_inline_bytes: 1024,
        };
        let shape = [1, 1, 1];
        let mut coordinate = session(
            edm::Solver::Deterministic
                .coordinate(shape, limits, false)
                .unwrap(),
        );
        let mut update = session(edm::Solver::Deterministic.update(shape, limits).unwrap());
        let sample = |x| Tensor::from_f32(&shape, &[x]).unwrap();
        // Diffusers 0.35.2 EDMDPMSolverMultistepScheduler with noise 0.23
        // and a synthetic model returning 0.31 * scaled_sample + 0.12 * t.
        for (schedule, expected) in [
            (
                Schedule {
                    solver: edm::Solver::Deterministic,
                    min: 0.002,
                    max: 80.,
                    data: 0.5,
                    spacing: Spacing::Karras(7.),
                    velocity: false,
                },
                [0.10209929, 0.10230944, 0.169526, 0.17638206],
            ),
            (
                Schedule {
                    solver: edm::Solver::Deterministic,
                    min: 0.3,
                    max: 500.,
                    data: 1.,
                    spacing: Spacing::Exponential,
                    velocity: true,
                },
                [95.70323, -0.14616042, 0.13019107, 0.13581896],
            ),
        ] {
            let mut grid = session(schedule.grid(shape, limits).unwrap());
            let noise = sample(0.23);
            for (n, target) in [1, 2, 7, 20].into_iter().zip(expected) {
                let steps = Tensor::from_i64(&[], &[n]).unwrap();
                let [rows, count, mut state]: [_; 3] = grid
                    .run(&[("steps", &steps), ("noise", &noise)])
                    .unwrap()
                    .try_into()
                    .ok()
                    .unwrap();
                assert_eq!(count.to_vec_i64(), [n]);
                let mut previous = sample(0.);
                for i in 0..n {
                    let step = Tensor::from_i64(&[], &[i]).unwrap();
                    let point = coordinate
                        .run(&[("step", &step), ("schedule", &rows), ("state", &state)])
                        .unwrap();
                    let prediction =
                        sample(point[0].to_vec_f32()[0] * 0.31 + point[1].to_vec_f32()[0] * 0.12);
                    [state, previous] = update
                        .run(&[
                            ("row", &point[2]),
                            ("state", &state),
                            ("previous", &previous),
                            ("prediction", &prediction),
                        ])
                        .unwrap()
                        .try_into()
                        .ok()
                        .unwrap();
                }
                let actual = state.to_vec_f32()[0];
                assert!(
                    (actual - target).abs() < 2e-5 * (1. + target.abs()),
                    "{n}: {actual} vs {target}"
                );
            }
        }
    }
    #[test]
    fn ipndm_grid_bounds_requests_and_preserves_adjacent_endpoints() {
        let mut graph = session(
            ipndm::grid(Limits {
                max_nodes: 64,
                ..LIMITS
            })
            .unwrap(),
        );
        for n in [1, 3, 10000, 17] {
            let steps = Tensor::from_i64(&[], &[n]).unwrap();
            let outputs = graph.run(&[("steps", &steps)]).unwrap();
            assert_eq!(outputs[0].shape, [n as usize, 5]);
            assert_eq!(outputs[1].to_vec_i64(), [n]);
            let data = outputs[0].to_vec_f32();
            let mut previous = [0., 1.];
            for row in data.chunks_exact(5) {
                assert_eq!(&row[1..3], &previous);
                let angle = row[2].atan2(row[1]) / std::f32::consts::FRAC_PI_2;
                assert!((row[0] - angle).abs() < 1e-6);
                assert!((row[1] * row[1] + row[2] * row[2] - 1.).abs() < 1e-6);
                previous.copy_from_slice(&row[3..]);
            }
            assert_eq!(previous, [1., 0.]);
        }
    }

    #[test]
    fn masked_caption_batches_trim_only_shared_trailing_padding() {
        let mut prefix = session(masked_caption_prefix(LIMITS, 67).unwrap());
        let mut restore = session(restore_caption(LIMITS, [2, 67, 2]).unwrap());

        for (row, last, extent) in [(0, 31, 32), (1, 32, 64), (0, 66, 67), (1, 4, 32)] {
            let mut ids = vec![0; 134];
            ids[0] = 3;
            ids[67] = 5;
            ids[row * 67 + last] = 1;
            let input = Tensor::from_i64(&[2, 67], &ids).unwrap();
            let out = prefix.run(&[("input_ids", &input)]).unwrap();
            let expected: Vec<_> = ids
                .chunks_exact(67)
                .flat_map(|x| x[..extent].iter().copied())
                .collect();
            assert_eq!(out[0].to_vec_i64(), expected);
            let caption = Tensor::from_f32(&[2, extent, 2], &vec![2.; 4 * extent]).unwrap();
            let padded = restore
                .run(&[("caption", &caption), ("mask", &out[1])])
                .unwrap();
            let expected: Vec<_> = ids
                .into_iter()
                .flat_map(|x| [if x == 0 { 0. } else { 2. }; 2])
                .collect();
            assert_eq!(padded[0].to_vec_f32(), expected);
        }
    }

    #[test]
    fn compact_captions_keep_runtime_eos_and_longer_negative_rows() {
        let mut graph = session(
            compact_caption_text(
                Limits {
                    max_nodes: 48,
                    ..LIMITS
                },
                96,
                1,
            )
            .unwrap(),
        );
        let mut ids = vec![0; 192];
        ids[..43].fill(7);
        ids[43] = 1;
        ids[96..99].copy_from_slice(&[2, 3, 1]);
        let ids = Tensor::from_i64(&[2, 96], &ids).unwrap();
        for (limit, extent) in [(96, 64), (35, 35), (16, 16), (96, 64)] {
            let length = Tensor::from_i64(&[], &[limit]).unwrap();
            let out = graph
                .run(&[("input_ids", &ids), ("length", &length)])
                .unwrap();
            let mut expected = vec![0; 2 * extent];
            let eos = 43.min(extent - 1);
            expected[..eos].fill(7);
            expected[eos] = 1;
            expected[extent..extent + 3].copy_from_slice(&[2, 3, 1]);
            assert_eq!(out[0].to_vec_i64(), expected);
            assert_eq!(
                out[1].to_vec_i64(),
                expected
                    .into_iter()
                    .map(|x| i64::from(x > 0))
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn caption_length_preserves_each_terminal_and_the_tower_padding_policy() {
        let ids = Tensor::from_i64(&[2, 5], &[3, 1, 0, 0, 0, 4, 5, 6, 7, 1]).unwrap();
        for masked in [true, false] {
            let mut graph = session(caption_text(LIMITS, 5, 1, masked).unwrap());
            for n in [3, 1, 6, 5, 3] {
                let length = Tensor::from_i64(&[], &[n]).unwrap();
                let result = graph.run(&[("input_ids", &ids), ("length", &length)]);
                if !(2..=5).contains(&n) {
                    assert!(result.is_err());
                    continue;
                }
                let out = result.unwrap();
                if n == 5 {
                    assert_eq!(out[0].to_vec_i64(), ids.to_vec_i64());
                } else {
                    assert_eq!(out[0].to_vec_i64(), [3, 1, 0, 4, 5, 1]);
                    assert_eq!(out[1].to_vec_i64(), [1, 1, i64::from(!masked), 1, 1, 1]);
                }
            }
        }
    }

    #[test]
    fn labels_broadcast_and_prepend_the_reserved_embedding_only_for_guidance() {
        let mut graph = session(label_groups(LIMITS, 10).unwrap());
        let batch = Tensor::from_i64(&[], &[2]).unwrap();
        for (labels, scale, expected) in [
            (&[9, 0][..], 4., &[10, 10, 9, 0][..]),
            (&[7], 1., &[7, 7]),
            (&[0, 9], 0., &[0, 9]),
            (&[3], 2., &[10, 10, 3, 3]),
        ] {
            let labels = Tensor::from_i64(&[labels.len()], labels).unwrap();
            let scale = Tensor::from_f32(&[], &[scale]).unwrap();
            let outputs = graph
                .run(&[("labels", &labels), ("batch", &batch), ("scale", &scale)])
                .unwrap();
            assert_eq!(outputs[1].to_vec_i64(), expected);
        }
    }

    #[test]
    fn caption_groups_select_the_positive_suffix_before_each_encoder() {
        let mut graph = session(caption_groups(LIMITS, &[("short", 2), ("long", 3)]).unwrap());
        let short = Tensor::from_i64(&[2, 2], &[0, 1, 2, 3]).unwrap();
        let long = Tensor::from_i64(&[2, 3], &[4, 5, 6, 7, 8, 9]).unwrap();
        for (scale, rows) in [(4., 2), (1., 1), (-1., 1), (1.01, 2)] {
            let scale = Tensor::from_f32(&[], &[scale]).unwrap();
            let out = graph
                .run(&[("scale", &scale), ("short", &short), ("long", &long)])
                .unwrap();
            assert_eq!(out[1].shape, [rows, 2]);
            assert_eq!(out[2].shape, [rows, 3]);
            assert_eq!(out[1].to_vec_i64(), [0, 1, 2, 3][4 - 2 * rows..]);
            assert_eq!(out[2].to_vec_i64(), [4, 5, 6, 7, 8, 9][6 - 3 * rows..]);
        }
    }

    #[test]
    fn guidance_follows_the_request_batch() {
        let mut graph = session(flow_text(LIMITS, 512, None, true).unwrap());
        for (batch, tokens, scale) in [(2, 4, 1.25), (1, 3, 2.0), (3, 2, 3.5)] {
            let ids = Tensor::from_i64(&[batch, tokens], &vec![0; batch * tokens]).unwrap();
            let value = Tensor::from_f32(&[], &[scale]).unwrap();
            let outputs = graph
                .run(&[("input_ids", &ids), ("guidance_scale", &value)])
                .unwrap();
            assert_eq!(outputs[0].shape, [batch]);
            assert_eq!(outputs[0].to_vec_f32(), vec![scale; batch]);
        }
    }

    #[test]
    fn grid_specialization_preserves_rows_and_removes_only_unit_gains() {
        use schedule::{FlowShift, Grid, Prediction, Solver, Spacing};
        let shape = LatentShape::Spatial {
            batch: 1,
            channels: 1,
            height: 1,
            width: 2,
        };
        let discrete = |solver| Grid::Discrete {
            alpha: vec![0.99, 0.9, 0.7, 0.4, 0.2, 0.1],
            spacing: Spacing::Leading { offset: 0 },
            solver,
        };
        let count = |g: &Graph, op: &str| g.nodes().values().filter(|n| n.op_type == op).count();
        let steps = Tensor::from_i64(&[], &[3]).unwrap();
        let state = Tensor::from_f32(&[1, 1, 1, 2], &[0.81, -0.43]).unwrap();
        let estimate = Tensor::from_f32(&[1, 1, 1, 2], &[-0.21, 0.68]).unwrap();
        for (grid, input_muls, solver_muls) in [
            (
                Grid::Flow {
                    shift: FlowShift::Fixed(2.),
                },
                0,
                1,
            ),
            (
                Grid::FlowLinspace {
                    shift: 3.,
                    training_steps: 1000,
                    time_scale: 1000.,
                },
                0,
                1,
            ),
            (
                discrete(Solver::Ddim {
                    prediction: Prediction::Velocity,
                    terminal_one: true,
                }),
                0,
                2,
            ),
            (
                discrete(Solver::Pndm {
                    terminal_one: false,
                }),
                0,
                2,
            ),
            (
                discrete(Solver::Euler {
                    prediction: Prediction::Epsilon,
                }),
                1,
                1,
            ),
            (
                discrete(Solver::Euler {
                    prediction: Prediction::Velocity,
                }),
                1,
                2,
            ),
        ] {
            let step = grid.step(shape);
            let prep = step.prepare(LIMITS, true, F, true).unwrap();
            let solve = step.solver(LIMITS, F).unwrap();
            assert_eq!(count(&prep, "Mul"), input_muls);
            assert_eq!(count(&solve, "Mul"), solver_muls);
            let half = step
                .prepare(LIMITS, false, DataType::Float16, false)
                .unwrap();
            assert_eq!(count(&half, "Cast"), 1);
            assert_eq!(count(&half, "Mul"), input_muls);
            let mut prep = session(prep);
            let mut solve = session(solve);
            let mut generic = session(shape.prepare_clip(LIMITS, true, F).unwrap());
            let mut reference = session(shape.solver(LIMITS, F).unwrap());
            let limits = Limits {
                max_nodes: 256,
                max_inline_bytes: 4096,
            };
            let rows = session(grid.build(limits, None).unwrap())
                .run(&[("steps", &steps)])
                .unwrap()
                .remove(0);
            for i in 0..rows.shape[0] {
                let index = Tensor::from_i64(&[], &[i as i64]).unwrap();
                let feeds = [("state", &state), ("step", &index), ("schedule", &rows)];
                let actual = prep.run(&feeds).unwrap();
                let expected = generic.run(&feeds).unwrap();
                for j in 0..2 {
                    assert_eq!(actual[j].shape, expected[j].shape);
                    assert_eq!(actual[j].to_vec_f32(), expected[j].to_vec_f32());
                }
                let args = [feeds[0], feeds[1], feeds[2], ("estimate", &estimate)];
                assert_eq!(
                    solve.run(&args).unwrap()[0].to_vec_f32(),
                    reference.run(&args).unwrap()[0].to_vec_f32()
                );
            }
        }
    }

    #[test]
    fn scheduled_guidance_preserves_batch_and_unscaled_state() {
        let profile = LatentShape::Spatial {
            batch: 2,
            channels: 1,
            height: 1,
            width: 2,
        };
        let mut prep = session(profile.prepare(LIMITS, true, F).unwrap());
        let mut cfg = session(profile.guidance(LIMITS, F).unwrap());
        let mut solver = session(profile.solver(LIMITS, F).unwrap());
        let state = Tensor::from_f32(&[2, 1, 1, 2], &[2., 4., 6., 8.]).unwrap();
        let step = Tensor::from_i64(&[], &[1]).unwrap();
        let table = Tensor::from_f32(&[2, 4], &[99., 1., 1., -1., 23.5, 0.5, 1.5, -0.25]).unwrap();
        let out = prep
            .run(&[("state", &state), ("step", &step), ("schedule", &table)])
            .unwrap();
        assert_eq!(out[0].shape, [4, 1, 1, 2]);
        assert_eq!(out[0].to_vec_f32(), [1., 2., 3., 4., 1., 2., 3., 4.]);
        assert_eq!(out[1].to_vec_f32(), [23.5; 4]);
        let clip = session(profile.prepare_clip(LIMITS, true, F).unwrap())
            .run(&[("state", &state), ("step", &step), ("schedule", &table)])
            .unwrap();
        assert_eq!(clip[0].to_vec_f32(), out[0].to_vec_f32());
        assert_eq!(clip[1].to_vec_f32(), [23.5; 2]);
        let p = Tensor::from_f32(&[4, 1, 1, 2], &[0., 1., 2., 3., 2., 3., 6., 7.]).unwrap();
        let scale = Tensor::from_f32(&[], &[2.]).unwrap();
        let estimate = cfg
            .run(&[("prediction", &p), ("guidance_scale", &scale)])
            .unwrap();
        assert_eq!(estimate[0].to_vec_f32(), [4., 5., 10., 11.]);
        let y = solver
            .run(&[
                ("state", &state),
                ("estimate", &estimate[0]),
                ("step", &step),
                ("schedule", &table),
            ])
            .unwrap();
        assert_eq!(y[0].shape, [2, 1, 1, 2]);
        assert_eq!(y[0].to_vec_f32(), [2., 4.75, 6.5, 9.25]);
    }
    #[test]
    fn policy_reuses_image_video_and_packed_sessions_across_requests() {
        let step = Tensor::from_i64(&[], &[0]).unwrap();
        let table = Tensor::from_f32(&[1, 4], &[0.75, 0.5, 1., -0.25]).unwrap();
        let scale = Tensor::from_f32(&[], &[2.]).unwrap();
        for profile in [
            LatentShape::FrameMajor {
                batch: 1,
                frames: 2,
                channels: 2,
                height: 4,
                width: 6,
            },
            LatentShape::Volume {
                batch: 1,
                channels: 2,
                frames: 2,
                height: 4,
                width: 6,
            },
            LatentShape::Spatial {
                batch: 1,
                channels: 2,
                height: 4,
                width: 6,
            },
            LatentShape::Packed {
                batch: 1,
                sequence: 6,
                width: 8,
            },
        ] {
            let mut prepare = session(profile.prepare(LIMITS, true, F).unwrap());
            let mut cfg = session(profile.guidance(LIMITS, F).unwrap());
            let mut solve = session(profile.solver(LIMITS, F).unwrap());
            for (batch, h, w) in [(1, 4, 6), (3, 6, 2), (2, 4, 4), (1, 4, 6)] {
                let dims = match profile {
                    LatentShape::FrameMajor { .. } => vec![batch, h / 2, 2, h, w],
                    LatentShape::Volume { .. } => vec![batch, 2, h / 2, h, w],
                    LatentShape::Spatial { .. } => vec![batch, 2, h, w],
                    LatentShape::Packed { .. } => vec![batch, h * w / 4, 8],
                };
                let n = dims.iter().product::<usize>();
                let state = Tensor::from_f32(&dims, &vec![4.; n]).unwrap();
                let x = prepare
                    .run(&[("state", &state), ("step", &step), ("schedule", &table)])
                    .unwrap();
                assert_eq!(x[0].to_vec_f32(), vec![2.; 2 * n]);
                assert_eq!(x[1].to_vec_f32(), vec![0.75; 2 * batch]);
                let mut predictions = vec![1.; n];
                predictions.resize(2 * n, 3.);
                let pred = Tensor::from_f32(&x[0].shape, &predictions).unwrap();
                let estimate = cfg
                    .run(&[("prediction", &pred), ("guidance_scale", &scale)])
                    .unwrap();
                assert_eq!(estimate[0].shape, dims);
                let y = solve
                    .run(&[
                        ("state", &state),
                        ("estimate", &estimate[0]),
                        ("step", &step),
                        ("schedule", &table),
                    ])
                    .unwrap();
                assert_eq!(y[0].shape, dims);
                assert_eq!(y[0].to_vec_f32(), vec![2.75; n]);
                if batch == 3 {
                    assert!(
                        cfg.run(&[("prediction", &state), ("guidance_scale", &scale)])
                            .is_err()
                    );
                }
            }
        }
    }

    #[test]
    fn packed_unguided_flow_keeps_one_batch() {
        let profile = LatentShape::Packed {
            batch: 1,
            sequence: 2,
            width: 2,
        };
        let state = Tensor::from_f32(&[1, 2, 2], &[1., 2., 3., 4.]).unwrap();
        let step = Tensor::from_i64(&[], &[0]).unwrap();
        let table = Tensor::from_f32(&[1, 4], &[0.75, 1., 1., -0.5]).unwrap();
        let out = session(profile.prepare(LIMITS, false, F).unwrap())
            .run(&[("state", &state), ("step", &step), ("schedule", &table)])
            .unwrap();
        assert_eq!(out[0].shape, [1, 2, 2]);
        assert_eq!(out[1].to_vec_f32(), [0.75]);
        let y = session(profile.solver(LIMITS, F).unwrap())
            .run(&[
                ("state", &state),
                ("estimate", &out[0]),
                ("step", &step),
                ("schedule", &table),
            ])
            .unwrap();
        assert_eq!(y[0].to_vec_f32(), [0.5, 1., 1.5, 2.]);
        assert!(
            LatentShape::Packed {
                batch: usize::MAX,
                sequence: 1,
                width: 1
            }
            .guidance(LIMITS, F)
            .is_err()
        );
    }

    #[test]
    fn correction_reuses_initial_state_and_does_not_displace_first_estimate() {
        let shape = LatentShape::Spatial {
            batch: 1,
            channels: 1,
            height: 1,
            width: 1,
        };
        let mut policy = session(shape.linear_multistep(LIMITS).unwrap());
        let scalar = |v| Tensor::from_f32(&[1, 1, 1, 1], &[v]).unwrap();
        let state = scalar(9.);
        let initial = scalar(7.);
        let mut history = [0., 0., 0.];
        // At evaluation one, 100 participates in the average but never enters
        // the subsequent second, third or fourth order estimate.
        for (step, (x, target)) in [
            (2., 2.),
            (100., 51.),
            (4., 5.),
            (8., (184. - 64. + 10.) / 12.),
            (16., (880. - 472. + 148. - 18.) / 24.),
            (32., (1760. - 944. + 296. - 36.) / 24.),
        ]
        .into_iter()
        .enumerate()
        {
            let [a, b, c] = history.map(scalar);
            let t = Tensor::from_i64(&[], &[i64::try_from(step).unwrap()]).unwrap();
            let pred = scalar(x);
            let y = policy
                .run(&[
                    ("step", &t),
                    ("state", &state),
                    ("initial", &initial),
                    ("estimate", &pred),
                    ("previous", &a),
                    ("older", &b),
                    ("oldest", &c),
                ])
                .unwrap();
            assert_eq!(y[0].to_vec_f32(), [if step == 1 { 7. } else { 9. }]);
            assert!(
                (y[1].to_vec_f32()[0] - target).abs() < 1e-5,
                "evaluation {step}"
            );
            history = [y[2].to_vec_f32()[0], history[0], history[1]];
        }
    }
    #[test]
    fn patches_preserve_batch_channel_and_scan_order() {
        let shape = |height, width| LatentShape::Spatial {
            batch: 2,
            channels: 2,
            height,
            width,
        };
        let spatial = shape(4, 6);
        let (packed, graph) = spatial.pack(LIMITS).unwrap();
        assert_eq!(packed.extents(false).unwrap(), [2, 6, 8]);
        let data = (0..96).map(|x| x as f32).collect::<Vec<_>>();
        let x = Tensor::from_f32(&[2, 2, 4, 6], &data).unwrap();
        let mut pack = session(graph);
        let tokens = pack.run(&[("latent", &x)]).unwrap();
        let expected = [0, 2, 4, 12, 14, 16, 48, 50, 52, 60, 62, 64]
            .into_iter()
            .flat_map(|base| [0, 1, 6, 7, 24, 25, 30, 31].map(|offset| (base + offset) as f32))
            .collect::<Vec<_>>();
        assert_eq!(tokens[0].to_vec_f32(), expected);
        assert_eq!(tokens[1].to_vec_i64(), [2, 3]);
        let mut unpack = session(spatial.unpack(LIMITS).unwrap());
        let out = unpack
            .run(&[("tokens", &tokens[0]), ("grid", &tokens[1])])
            .unwrap();
        assert_eq!(out[0].shape, [2, 2, 4, 6]);
        assert_eq!(out[0].to_vec_f32(), data);
        for grid in [[0, 3], [-1, 3], [2, 4]] {
            let grid = Tensor::from_i64(&[2], &grid).unwrap();
            assert!(
                unpack
                    .run(&[("tokens", &tokens[0]), ("grid", &grid)])
                    .is_err()
            );
        }
        for dims in [[1, 2, 3, 4], [1, 2, 4, 5]] {
            let x = Tensor::from_f32(&dims, &vec![0.; dims.iter().product()]).unwrap();
            assert!(pack.run(&[("latent", &x)]).is_err());
        }
        for (b, h, w) in [(1, 6, 4), (3, 2, 8), (1, 4, 4), (2, 4, 6)] {
            let data = (0..b * 2 * h * w).map(|i| i as f32).collect::<Vec<_>>();
            let x = Tensor::from_f32(&[b, 2, h, w], &data).unwrap();
            let tokens = pack.run(&[("latent", &x)]).unwrap();
            assert_eq!(tokens[0].shape, [b, h * w / 4, 8]);
            assert_eq!(tokens[1].to_vec_i64(), [(h / 2) as i64, (w / 2) as i64]);
            let restored = unpack
                .run(&[("tokens", &tokens[0]), ("grid", &tokens[1])])
                .unwrap();
            assert_eq!(restored[0].shape, [b, 2, h, w]);
            assert_eq!(restored[0].to_vec_f32(), data);
        }
        for bad in [
            shape(1, 2),
            shape(2, 3),
            shape(0, 4),
            shape(usize::MAX, 2),
            packed,
        ] {
            assert!(bad.pack(LIMITS).is_err());
            assert!(bad.unpack(LIMITS).is_err());
        }
    }
}
