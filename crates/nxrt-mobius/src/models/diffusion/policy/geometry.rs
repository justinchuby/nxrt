//! Bounded spatial and waveform requests for diffusion models.
use super::*;
use crate::state::RngDistribution;

#[derive(Clone, Copy)]
pub enum PromptLayout {
    Positive,
    NegativeFirst,
}

impl PromptLayout {
    pub fn groups(self) -> usize {
        match self {
            Self::Positive => 1,
            Self::NegativeFirst => 2,
        }
    }
}

#[derive(Clone, Copy)]
pub enum ImageBatch {
    Fixed,
    /// One NCTHW clip. The request count selects frames up to this limit.
    ClipFrames(std::num::NonZeroUsize),
    /// Dynamic batch bounded by the pixel budget alone.
    Unconditional,
    /// Infer the image count from a vector of per-image labels.
    ClassLabels,
    SharedPrompt(usize),
    PromptRows {
        layout: PromptLayout,
        minimum: usize,
        limit: usize,
    },
}

impl ImageBatch {
    pub fn dynamic(self) -> bool {
        !matches!(self, Self::Fixed)
    }

    pub fn frame_limit(self) -> Option<usize> {
        match self {
            Self::ClipFrames(n) => Some(n.get()),
            _ => None,
        }
    }

    pub fn limit(self) -> Option<usize> {
        match self {
            Self::Fixed | Self::Unconditional | Self::ClassLabels => None,
            Self::ClipFrames(n) => Some(n.get()),
            Self::SharedPrompt(n) | Self::PromptRows { limit: n, .. } => Some(n),
        }
    }
}

#[derive(Clone, Copy)]
pub struct ImageGeometry {
    pub batch: ImageBatch,
    pub channels: usize,
    pub patch: std::num::NonZeroUsize,
    pub expansion: usize,
    pub max_pixels: usize,
    pub max_side: Option<usize>,
    pub time_id_rows: Option<usize>,
}

/// Spatial units of the source tensor for a diffusion edit.
#[derive(Clone, Copy)]
pub enum EditSource {
    Rgb,
    Latent,
}

fn requested_axis(g: &mut GraphBuilder, name: &str, side: &Value, factor: i64) -> Result<Value> {
    let pixels = g.input(name, DataType::Int64, vec![])?;
    let supplied = g.input(&format!("{name}_present"), DataType::Bool, vec![])?;
    let mut op = g.ops();
    let actual = op.onnx("Mul", &[side.into(), Input::I64(factor)], &[])?;
    let requested = op.onnx(
        "Where",
        &[(&supplied).into(), (&pixels).into(), (&actual).into()],
        &[],
    )?;
    let equal = op.onnx("Equal", &[(&actual).into(), (&requested).into()], &[])?;
    let guard = valid_index(&mut op, &equal)?;
    op.add(&actual, &guard)
}

impl ImageGeometry {
    /// Resolve the request from the source before drawing noise. No source
    /// pixels leave this graph, only three scalar shape values.
    pub fn source_geometry(self, limits: Limits, source: EditSource) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let (channels, factor) = match source {
            EditSource::Rgb => (3, 1),
            EditSource::Latent => (
                self.channels,
                i64::try_from(self.expansion).map_err(|_| invalid("VAE expansion overflow"))?,
            ),
        };
        let dims = vec![
            g.symbol("batch")?,
            channels.into(),
            g.symbol("height")?,
            g.symbol("width")?,
        ];
        let input = g.input("source", F, dims)?;
        let shape = g.ops().shape(&input)?;
        for (name, axis, scale) in [("batch", 0, 1), ("height", 2, factor), ("width", 3, factor)] {
            let side = column(&mut g.ops(), &shape, axis)?;
            let actual = requested_axis(&mut g, name, &side, scale)?;
            g.output(&format!("resolved_{name}"), &actual)?;
        }
        g.finish()
    }

    // Check each divisor before use. Bounding the product through division
    // avoids overflow even for INT64_MAX requests and zero-sized noise.
    // All three bounds contribute to the guard. Apply it only to the
    // dimensions actually consumed by each caller.
    fn extent_guard(
        self,
        op: &mut OpBuilder<'_>,
        b: &Value,
        h: &Value,
        w: &Value,
    ) -> Result<Value> {
        let area = self
            .expansion
            .checked_mul(self.expansion)
            .filter(|&n| n > 0 && self.channels > 0)
            .ok_or_else(|| invalid("invalid image expansion or channel count"))?;
        let limit = (self.max_pixels.min(isize::MAX as usize / 12) / area)
            .min(isize::MAX as usize / 4 / self.channels);
        if limit == 0 {
            return Err(invalid("pixel budget cannot fit a latent cell"));
        }
        let cap = self.batch.limit().unwrap_or(limit).min(limit);
        let minimum = match self.batch {
            ImageBatch::PromptRows { minimum, .. } => i64::try_from(minimum)
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| invalid("invalid minimum row count"))?,
            _ => 1,
        };
        let valid = op.onnx("GreaterOrEqual", &[b.into(), Input::I64(minimum)], &[])?;
        let small = op.onnx("LessOrEqual", &[b.into(), Input::I64(cap as i64)], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&small).into()], &[])?;
        let safe_b = op.onnx("Where", &[(&valid).into(), b.into(), Input::I64(1)], &[])?;
        let per_image = op.onnx("Div", &[Input::I64(limit as i64), (&safe_b).into()], &[])?;
        let positive = op.onnx("Greater", &[h.into(), Input::I64(0)], &[])?;
        let safe_h = op.onnx("Where", &[(&positive).into(), h.into(), Input::I64(1)], &[])?;
        let bound = op.onnx("Div", &[(&per_image).into(), (&safe_h).into()], &[])?;
        let pos_w = op.onnx("Greater", &[w.into(), Input::I64(0)], &[])?;
        let within = op.onnx("LessOrEqual", &[w.into(), (&bound).into()], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&positive).into()], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&pos_w).into()], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&within).into()], &[])?;
        let mut valid = valid;
        if let Some(max_side) = self.max_side {
            let cap = i64::try_from(max_side / self.expansion)
                .map_err(|_| invalid("pixel side bound overflow"))?;
            let longest = op.onnx("Max", &[h.into(), w.into()], &[])?;
            let fits = op.onnx("LessOrEqual", &[(&longest).into(), Input::I64(cap)], &[])?;
            valid = op.onnx("And", &[(&valid).into(), (&fits).into()], &[])?;
        }
        if self.patch.get() > 1 {
            let patch =
                i64::try_from(self.patch.get()).map_err(|_| invalid("patch extent overflow"))?;
            for side in [h, w] {
                let rem = op.onnx("Mod", &[side.into(), Input::I64(patch)], &[])?;
                let aligned = op.onnx("Equal", &[(&rem).into(), Input::I64(0)], &[])?;
                valid = op.onnx("And", &[(&valid).into(), (&aligned).into()], &[])?;
            }
        }
        valid_index(op, &valid)
    }

    /// Build one draw with no full-size template tensor.
    pub fn draw(self, limits: Limits) -> Result<Graph> {
        let (c, f) = (self.channels as i64, self.expansion as i64);
        let mut g = GraphBuilder::new(limits);
        let batch = g.input("batch", DataType::Int64, vec![])?;
        let batch = if let ImageBatch::PromptRows { layout, .. } = self.batch {
            let supplied = g.input("batch_present", DataType::Bool, vec![])?;
            let (ids, second) = prompt_rows(&mut g, self.time_id_rows.is_some())?;
            prompt_batch(
                &mut g.ops(),
                layout,
                &ids,
                second.as_ref(),
                &batch,
                Some(&supplied),
            )?
            .0
        } else if matches!(self.batch, ImageBatch::ClassLabels) {
            let supplied = g.input("batch_present", DataType::Bool, vec![])?;
            let n = g.symbol("label_count")?;
            let labels = g.input("labels", DataType::Int64, vec![n])?;
            let mut op = g.ops();
            let shape = op.shape(&labels)?;
            let count = column(&mut op, &shape, 0)?;
            let shared = op.onnx("Equal", &[(&count).into(), Input::I64(1)], &[])?;
            let keep = op.onnx("Or", &[(&shared).into(), (&supplied).into()], &[])?;
            op.onnx(
                "Where",
                &[(&keep).into(), (&batch).into(), (&count).into()],
                &[],
            )?
        } else {
            batch
        };
        let seed = g.input("seed", DataType::Uint64, vec![])?;
        let height = g.input("height", DataType::Int64, vec![])?;
        let width = g.input("width", DataType::Int64, vec![])?;
        let mut op = g.ops();
        let mut axis = |pixels: &Value| -> Result<Value> {
            let cells = op.onnx("Div", &[pixels.into(), Input::I64(f)], &[])?;
            let restored = op.onnx("Mul", &[(&cells).into(), Input::I64(f)], &[])?;
            let aligned = op.onnx("Equal", &[pixels.into(), (&restored).into()], &[])?;
            let guard = valid_index(&mut op, &aligned)?;
            op.add(&cells, &guard)
        };
        let h = axis(&height)?;
        let w = axis(&width)?;
        let guard = self.extent_guard(&mut op, &batch, &h, &w)?;
        let b = op.add(&batch, &guard)?;
        let h = op.add(&h, &guard)?;
        let w = op.add(&w, &guard)?;
        let area = op.mul(&h, &w)?;
        let cells = op.mul(&b, &area)?;
        let size = op.onnx("Mul", &[(&cells).into(), Input::I64(c)], &[])?;
        let b = op.reshape_to(&b, &[1])?;
        let h = op.reshape_to(&h, &[1])?;
        let w = op.reshape_to(&w, &[1])?;
        let shape = if self.batch.frame_limit().is_some() {
            concatenate_dims(
                &mut op,
                &[Input::Ints(&[1, c]), (&b).into(), (&h).into(), (&w).into()],
            )?
        } else {
            concatenate_dims(
                &mut op,
                &[(&b).into(), Input::Ints(&[c]), (&h).into(), (&w).into()],
            )?
        };
        let root = op.philox_root(&seed)?;
        let noise = op.philox_samples_sized(&root, &shape, &size, RngDistribution::Normal)?;
        g.output("samples", &noise)?;
        g.finish()
    }

    pub(super) fn check(
        self,
        g: &mut GraphBuilder,
        latent: &Value,
        steps: &Value,
    ) -> Result<(Value, Option<Value>)> {
        let f = self.expansion as i64;
        let shape = g.ops().shape(latent)?;
        let count_axis = if self.batch.frame_limit().is_some() {
            2
        } else {
            0
        };
        let b = column(&mut g.ops(), &shape, count_axis)?;
        let h = column(&mut g.ops(), &shape, -2)?;
        let w = column(&mut g.ops(), &shape, -1)?;
        let guard = self.extent_guard(&mut g.ops(), &b, &h, &w)?;
        let h = g.ops().add(&h, &guard)?;
        let w = g.ops().add(&w, &guard)?;
        let height = requested_axis(g, "height", &h, f)?;
        let width = requested_axis(g, "width", &w, f)?;
        if self.batch.dynamic() {
            let b = g.ops().add(&b, &guard)?;
            let actual = requested_axis(g, "batch", &b, 1)?;
            g.output("actual_batch", &actual)?;
        }
        let mut op = g.ops();
        let valid = op.onnx("Greater", &[(&height).into(), Input::I64(0)], &[])?;
        let ok = op.onnx("Greater", &[(&width).into(), Input::I64(0)], &[])?;
        let valid = op.onnx("And", &[(&valid).into(), (&ok).into()], &[])?;
        let checked = op.onnx(
            "Where",
            &[(&valid).into(), steps.into(), Input::I64(0)],
            &[],
        )?;
        let Some(rows) = self.time_id_rows else {
            return Ok((checked, None));
        };
        let h = op.reshape_to(&height, &[1])?;
        let w = op.reshape_to(&width, &[1])?;
        let row = concatenate_dims(
            &mut op,
            &[
                (&h).into(),
                (&w).into(),
                Input::Ints(&[0, 0]),
                (&h).into(),
                (&w).into(),
            ],
        )?;
        let row = op.cast(&row, F)?;
        let ids = op.onnx(
            "Expand",
            &[(&row).into(), Input::Ints(&[rows as i64, 6])],
            &[],
        )?;
        Ok((checked, Some(ids)))
    }
}

/// An audio request is measured in samples per channel. The denoiser
/// operates on a whole number of downsampling blocks.
#[derive(Clone, Copy)]
pub struct WaveGeometry {
    channels: usize,
    alignment: usize,
    maximum: usize,
}

impl WaveGeometry {
    pub fn new(channels: usize, alignment: usize, maximum: usize) -> Result<Self> {
        if channels == 0
            || !alignment.is_power_of_two()
            || !maximum.is_multiple_of(alignment)
            || maximum / alignment < 3
            || maximum > i32::MAX as usize
            || maximum
                .checked_mul(channels)
                .is_none_or(|n| n > isize::MAX as usize / 4)
        {
            return Err(invalid(
                "invalid waveform channel count, alignment or sample budget",
            ));
        }
        Ok(Self {
            channels,
            alignment,
            maximum,
        })
    }

    fn padded(self, op: &mut OpBuilder<'_>, samples: &Value) -> Result<Value> {
        // Validate before adding the round-up bias, even for INT64_MAX.
        let safe = bounded_extent(op, samples, 3 * self.alignment, self.maximum)?;
        let block = self.alignment as i64;
        let biased = op.onnx("Add", &[(&safe).into(), Input::I64(block - 1)], &[])?;
        let blocks = op.onnx("Div", &[(&biased).into(), Input::I64(block)], &[])?;
        op.onnx("Mul", &[(&blocks).into(), Input::I64(block)], &[])
    }

    pub fn draw(self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let seed = g.input("seed", DataType::Uint64, vec![])?;
        let samples = g.input("audio_samples", DataType::Int64, vec![])?;
        let mut op = g.ops();
        let n = self.padded(&mut op, &samples)?;
        let noise = audio_noise(&mut op, &seed, &n, self.channels, false)?;
        g.output("samples", &noise)?;
        g.finish()
    }

    pub(super) fn check(self, g: &mut GraphBuilder, steps: &Value) -> Result<(Value, Value)> {
        let n = g.symbol("padded_samples")?;
        let wave = g.input("wave", F, vec![1.into(), self.channels.into(), n])?;
        let samples = g.input("audio_samples", DataType::Int64, vec![])?;
        let present = g.input("samples_present", DataType::Bool, vec![])?;
        let mut op = g.ops();
        let shape = op.shape(&wave)?;
        let actual = column(&mut op, &shape, 2)?;
        let requested = op.onnx(
            "Where",
            &[(&present).into(), (&samples).into(), (&actual).into()],
            &[],
        )?;
        let padded = self.padded(&mut op, &requested)?;
        let valid = op.onnx("Equal", &[(&padded).into(), (&actual).into()], &[])?;
        let guard = valid_index(&mut op, &valid)?;
        Ok((op.add(steps, &guard)?, requested))
    }

    /// Crop only after denoising. The sampling grid validated the length.
    pub fn finish(self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let n = g.symbol("padded_samples")?;
        let raw = g.input("raw", F, vec![1.into(), self.channels.into(), n])?;
        let samples = g.input("audio_samples", DataType::Int64, vec![])?;
        let mut op = g.ops();
        let prefix = audio_prefix(&mut op, &raw, &samples)?;
        let audio = op.onnx(
            "Clip",
            &[(&prefix).into(), Input::F32(-1.), Input::F32(1.)],
            &[],
        )?;
        g.output("audio", &audio)?;
        g.finish()
    }
}

/// Apply a binary repaint mask in normalized RGB space and sample it at
/// the VAE lattice origins (nearest, asymmetric coordinates).
pub fn inpaint_mask(limits: Limits, expansion: usize) -> Result<Graph> {
    let stride = i64::try_from(expansion)
        .ok()
        .filter(|&s| s > 0)
        .ok_or_else(|| invalid("invalid mask stride"))?;
    let mut g = GraphBuilder::new(limits);
    let (b, h, w) = (g.symbol("batch")?, g.symbol("height")?, g.symbol("width")?);
    let rgb = g.input("rgb", F, vec![b, 3.into(), h, w])?;
    let mask = g.input("mask", F, vec![b, 1.into(), h, w])?;
    let strength = g.input("strength", F, vec![])?;
    let mut op = g.ops();
    let full = op.onnx("Equal", &[(&strength).into(), Input::F32(1.)], &[])?;
    let repaint = op.onnx("GreaterOrEqual", &[(&mask).into(), Input::F32(0.5)], &[])?;
    let masked = op.onnx(
        "Where",
        &[(&repaint).into(), Input::F32(0.), (&rgb).into()],
        &[],
    )?;
    let small = if stride == 1 {
        repaint
    } else {
        op.onnx(
            "Slice",
            &[
                (&repaint).into(),
                Input::Ints(&[0, 0]),
                Input::Ints(&[i64::MAX, i64::MAX]),
                Input::Ints(&[2, 3]),
                Input::Ints(&[stride, stride]),
            ],
            &[],
        )?
    };
    let binary = op.cast(&small, F)?;
    g.output("masked_rgb", &masked)?;
    g.output("latent_mask", &binary)?;
    g.output("full", &full)?;
    g.finish()
}

/// Validate a half-open clip window before encoding text or running the solver.
pub fn audio_window(
    limits: Limits,
    capacity: usize,
    eos: i64,
    samples: usize,
    decoded: usize,
) -> Result<Graph> {
    if decoded == 0 || decoded > samples || samples > i64::MAX as usize {
        return Err(invalid("invalid audio length"));
    }
    let mut g = GraphBuilder::new(limits);
    let ids = g.input(
        "input_ids",
        DataType::Int64,
        vec![2.into(), capacity.into()],
    )?;
    let (ids, mask, _) = prepare_tokens(
        &mut g,
        &ids,
        capacity,
        Some(eos),
        &TextLayout::Caption { mask_padding: true },
    )?;
    let start = g.input("start_sample", DataType::Int64, vec![])?;
    let count = g.input("audio_samples", DataType::Int64, vec![])?;
    let supplied = g.input("samples_present", DataType::Bool, vec![])?;
    let scale = g.input("guidance_scale", F, vec![])?;
    let negative = g.input("negative_present", DataType::Bool, vec![])?;
    let mut op = g.ops();
    let start = bounded_extent(&mut op, &start, 0, decoded - 1)?;
    // Compare against available space before adding untrusted offsets.
    let count = bounded_extent(&mut op, &count, 1, decoded)?;
    let available = op.onnx("Sub", &[Input::I64(decoded as i64), (&start).into()], &[])?;
    let fits = op.onnx("LessOrEqual", &[(&count).into(), (&available).into()], &[])?;
    let omitted = op.onnx("Not", &[(&supplied).into()], &[])?;
    let valid = op.onnx("Or", &[(&omitted).into(), (&fits).into()], &[])?;
    let guard = valid_index(&mut op, &valid)?;
    let count = op.onnx("Min", &[(&count).into(), (&available).into()], &[])?;
    let end = op.add(&start, &count)?;
    let end = op.onnx(
        "Where",
        &[
            (&supplied).into(),
            (&end).into(),
            Input::I64(samples as i64),
        ],
        &[],
    )?;
    let end = op.add(&end, &guard)?;
    // Diffusers disables classifier-free guidance for scales <= 1.
    let (enabled, indices) = cfg_rows(&mut op, &scale, Input::I64(1))?;
    let encode = op.onnx("And", &[(&negative).into(), (&enabled).into()], &[])?;

    for (i, tokens, attention) in [(0, "neg_ids", "neg_mask"), (1, "pos_ids", "pos_mask")] {
        let indices = [i];
        let tok = op.onnx("Gather", &[(&ids).into(), Input::Ints(&indices)], &[])?;
        let attn = op.onnx("Gather", &[(&mask).into(), Input::Ints(&indices)], &[])?;
        g.output(tokens, &tok)?;
        g.output(attention, &attn)?;
        op = g.ops();
    }
    g.output("mask", &mask)?;
    g.output("enabled", &enabled)?;
    g.output("indices", &indices)?;
    g.output("encode_negative", &encode)?;
    g.output("start", &start)?;
    g.output("end", &end)?;
    g.finish()
}

pub fn crop_audio(limits: Limits, channels: usize) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let n = g.symbol("full_samples")?;
    let wave = g.input("wave", F, vec![1.into(), channels.into(), n])?;
    let start = g.input("start", DataType::Int64, vec![])?;
    let end = g.input("end", DataType::Int64, vec![])?;
    let mut op = g.ops();
    let start = op.reshape_to(&start, &[1])?;
    let end = op.reshape_to(&end, &[1])?;
    let crop = op.onnx(
        "Slice",
        &[
            (&wave).into(),
            (&start).into(),
            (&end).into(),
            Input::Ints(&[2]),
        ],
        &[],
    )?;
    g.output("audio", &crop)?;
    g.finish()
}

/// Number of samples produced by a strided decoder whose odd strides drop
/// one sample at each stage. Ratios are stored in encoder order.
pub fn decoded_samples(frames: usize, ratios: &[usize]) -> Result<usize> {
    ratios
        .iter()
        .rev()
        .try_fold(frames, |n, s| n.checked_mul(*s)?.checked_sub(s % 2))
        .ok_or_else(|| {
            invalid("audio sample count overflow; check decoder strides and frame count")
        })
}

/// Draw [1, frames, channels] noise for whole latent patches. Bound the
/// request before allocating, including a partial final decoder hop.
pub fn draw_audio_latents(
    limits: Limits,
    channels: usize,
    patch: usize,
    ratios: &[usize],
    maximum: usize,
) -> Result<Graph> {
    let hop = ratios
        .iter()
        .try_fold(1usize, |n, s| n.checked_mul(*s))
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            invalid("expected nonzero decoder strides fitting the audio sample budget")
        })?;
    let loss = hop - decoded_samples(1, ratios)?;
    let block = hop
        .checked_mul(patch)
        .filter(|&v| v > 0 && v <= i32::MAX as usize)
        .ok_or_else(|| invalid("audio patch size times decoder hop must fit a positive i32"))?;
    if channels == 0
        || maximum == 0
        || maximum > i32::MAX as usize
        || (maximum + loss)
            .div_ceil(block)
            .checked_mul(patch)
            .and_then(|n| n.checked_mul(channels))
            .is_none_or(|n| n > i32::MAX as usize)
    {
        return Err(invalid(
            "invalid latent audio budget; use a positive sample limit with at most i32::MAX noise elements",
        ));
    }
    let mut g = GraphBuilder::new(limits);
    let seed = g.input("seed", DataType::Uint64, vec![])?;
    let samples = g.input("audio_samples", DataType::Int64, vec![])?;
    let mut op = g.ops();
    let safe = bounded_extent(&mut op, &samples, 1, maximum)?;
    let biased = op.onnx(
        "Add",
        &[(&safe).into(), Input::I64((loss + block - 1) as i64)],
        &[],
    )?;
    let blocks = op.onnx("Div", &[(&biased).into(), Input::I64(block as i64)], &[])?;
    let frames = op.onnx("Mul", &[(&blocks).into(), Input::I64(patch as i64)], &[])?;
    let noise = audio_noise(&mut op, &seed, &frames, channels, true)?;
    g.output("samples", &noise)?;
    g.finish()
}

fn audio_noise(
    op: &mut OpBuilder<'_>,
    seed: &Value,
    n: &Value,
    channels: usize,
    channels_last: bool,
) -> Result<Value> {
    let c = channels as i64;
    let size = op.onnx("Mul", &[n.into(), Input::I64(c)], &[])?;
    let n = op.reshape_to(n, &[1])?;
    let shape = if channels_last {
        concatenate_dims(op, &[Input::Ints(&[1]), (&n).into(), Input::Ints(&[c])])?
    } else {
        concatenate_dims(op, &[Input::Ints(&[1, c]), (&n).into()])?
    };
    let root = op.philox_root(seed)?;
    op.philox_samples_sized(&root, &shape, &size, RngDistribution::Normal)
}

/// Retain the requested prefix after synthesis, before measuring the peak.
pub fn audio_prefix(op: &mut OpBuilder<'_>, raw: &Value, samples: &Value) -> Result<Value> {
    let end = op.reshape_to(samples, &[1])?;
    op.onnx(
        "Slice",
        &[
            raw.into(),
            Input::Ints(&[0]),
            (&end).into(),
            Input::Ints(&[2]),
        ],
        &[],
    )
}
