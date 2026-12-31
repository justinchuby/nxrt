//! Conditional spatial denoiser with skip connections at each resolution.
use super::{
    EncoderContext, GroupNorm, ResidualBlock, SpatialContext, SpatialTransformer, TimeEmbedding,
    invalid,
};
use crate::{
    Result,
    builder::{Module, OpBuilder, Value},
    models::{prompt_pixel_decoder::nearest_like, spatial_conv::SpatialProjection},
    nn::Activation,
};
use nxrt_ir::Attribute;

pub enum UnetAttention {
    /// Ordered spatial transformers. None selects a second self-attention.
    Context(Vec<(Option<usize>, SpatialTransformer)>),
    Raster {
        norm: GroupNorm,
        attention: Box<crate::models::spatial_prompt_encoder::PromptAttention>,
        heads: i64,
    },
}

pub struct ConditionedLayer {
    pub temporal: Option<Box<super::TemporalResidual>>,
    pub motion: Option<Box<super::MotionTransformer>>,
    pub residual: ResidualBlock,
    pub attention: Option<UnetAttention>,
}

pub struct ResolutionStage {
    pub layers: Vec<ConditionedLayer>,
    /// Strided convolution on descent, convolution after nearest resize on ascent.
    pub transition: Option<SpatialProjection>,
}

pub(super) enum MotionAxes {
    Fixed(i64, i64),
    Dynamic(Value, Value),
}

pub enum ClipLayout {
    Fixed([i64; 2]),
    /// Frame-major rows with a common sampling time across guidance groups.
    SharedStep,
}

/// The shared contracting path of a denoiser and its control network.
pub struct UnetEncoder {
    pub channels: usize,
    pub input: SpatialProjection,
    pub time: TimeEmbedding,
    pub down: Vec<ResolutionStage>,
    pub middle: Vec<ConditionedLayer>,
}

pub struct ConditionalUnet {
    pub output_channels: usize,
    pub clips: Option<ClipLayout>,
    pub encoder: UnetEncoder,
    pub up: Vec<ResolutionStage>,
    pub norm: GroupNorm,
    pub output: SpatialProjection,
}

type Map = (Value, usize);
struct Condition<'a> {
    clips: Option<MotionAxes>,
    ctx: &'a SpatialContext<'a>,
    time: Value,
    contexts: &'a [EncoderContext<'a>],
}

impl Condition<'_> {
    fn apply(&self, op: &mut OpBuilder<'_>, layer: &ConditionedLayer, (x, c): Map) -> Result<Map> {
        let (mut y, width) = layer
            .residual
            .forward(op, self.ctx, &x, c, Some(&self.time))?;
        if let Some(time) = &layer.temporal {
            y = time.forward(op, self.ctx, &y, width, &self.time)?;
        }
        if let Some(attn) = &layer.attention {
            y = match attn {
                UnetAttention::Context(layers) => {
                    if layers.is_empty() {
                        return Err(invalid("empty UNet attention sequence"));
                    }
                    for (source, layer) in layers {
                        let context = source
                            .map(|index| {
                                self.contexts
                                    .get(index)
                                    .copied()
                                    .ok_or_else(|| invalid("missing UNet encoder context"))
                            })
                            .transpose()?;
                        y = layer.conditioned(op, self.ctx, &y, width, context)?;
                    }
                    y
                }
                UnetAttention::Raster {
                    norm,
                    attention,
                    heads,
                } => super::decoder::raster_attention(
                    op, self.ctx, &y, width, norm, attention, *heads,
                )?,
            };
        }
        if let Some(motion) = &layer.motion {
            y = motion.forward(
                op,
                self.ctx,
                &y,
                width,
                self.clips
                    .as_ref()
                    .ok_or_else(|| invalid("missing motion clip layout"))?,
            )?;
        }
        Ok((y, width))
    }
}

impl ConditionalUnet {
    fn validate(&self) -> Result<()> {
        if self.encoder.channels == 0
            || self.encoder.down.is_empty()
            || self.encoder.middle.is_empty()
            || self.encoder.down.len() != self.up.len()
        {
            return Err(invalid(
                "provide a nonempty UNet with matching down and up resolutions",
            ));
        }
        for (i, (down, up)) in self
            .encoder
            .down
            .iter()
            .zip(self.up.iter().rev())
            .enumerate()
        {
            if down.layers.is_empty()
                || up.layers.len() != down.layers.len() + 1
                || down.transition.is_some() != (i + 1 < self.encoder.down.len())
                || up.transition.is_some() != (i > 0)
            {
                return Err(invalid(format!(
                    "resolution {i} requires one extra up layer for the entry skip and transitions between stages"
                )));
            }
        }
        Ok(())
    }

    /// Extra conditioning, when supplied, has already been projected to the time width.
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        sample: &Value,
        timestep: Value,
        text: Option<&Value>,
        extra: Option<&Value>,
    ) -> Result<Value> {
        let context = text.map(EncoderContext::from);
        self.forward_with_contexts(op, ctx, sample, timestep, context.as_slice(), extra)
    }

    pub fn forward_with_contexts(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        sample: &Value,
        timestep: Value,
        contexts: &[EncoderContext<'_>],
        extra: Option<&Value>,
    ) -> Result<Value> {
        self.forward_conditioned(op, ctx, sample, timestep, contexts, extra, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_conditioned(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        sample: &Value,
        timestep: Value,
        contexts: &[EncoderContext<'_>],
        extra: Option<&Value>,
        residuals: Option<&[Value]>,
    ) -> Result<Value> {
        self.validate()?;
        let (clips, timestep) = match &self.clips {
            Some(ClipLayout::SharedStep) => {
                // Guidance duplicates samples but shares the frame timeline.
                // All temporal view parameters depend only on input shapes.
                let f = op.shape(&timestep)?;
                let rows = op.shape_span(sample, 0..1)?;
                let groups = op.onnx("Div", &[(&rows).into(), (&f).into()], &[])?;
                (
                    Some(MotionAxes::Dynamic(groups, f)),
                    super::flow::slice_axis(op, &timestep, 0, 1, 0)?,
                )
            }
            Some(ClipLayout::Fixed([b, f])) => (Some(MotionAxes::Fixed(*b, *f)), timestep),
            None => (None, timestep),
        };
        let mut embedding = self.encoder.time.forward(op, timestep)?;
        if let Some(extra) = extra {
            embedding = op.add(&embedding, extra)?;
        }
        // Embed each timestep once per clip. For a single clip the projected
        // time vector broadcasts directly at each residual addition.
        let mut time = Activation::Silu.forward(op, embedding)?;
        if let Some(ClipLayout::Fixed([b, f])) = self.clips
            && b > 1
            && f > 1
        {
            let d = self.encoder.time.output.output_width() as i64;
            time = op.reshape_to(&time, &[b, 1, d])?;
            time = op.onnx(
                "Expand",
                &[(&time).into(), crate::builder::Input::Ints(&[b, f, d])],
                &[],
            )?;
            time = op.reshape_to(&time, &[-1, d])?;
        }
        let cond = Condition {
            clips,
            ctx,
            time,
            contexts,
        };
        let (mut skips, mut h) = self.encoder.encode(op, &cond, sample, None)?;
        if let Some(residuals) = residuals {
            if residuals.len() != skips.len() + 1 {
                return Err(invalid(
                    "supply one residual per UNet skip and one for the middle block",
                ));
            }
            // The original down path must complete before adding control.
            for ((value, _), delta) in skips.iter_mut().chain([&mut h]).zip(residuals) {
                *value = op.add(value, delta)?;
            }
        }
        for stage in &self.up {
            for layer in &stage.layers {
                let (skip, c) = skips.pop().ok_or_else(|| invalid("missing UNet skip"))?;
                let joined = op.onnx(
                    "Concat",
                    &[(&h.0).into(), (&skip).into()],
                    &[("axis", Attribute::Int(1))],
                )?;
                let channels =
                    h.1.checked_add(c)
                        .ok_or_else(|| invalid("skip channels overflow"))?;
                h = cond.apply(op, layer, (joined, channels))?;
            }
            if let Some(conv) = &stage.transition {
                // Target the next skip exactly, including odd latent dimensions.
                let target = skips
                    .last()
                    .ok_or_else(|| invalid("missing UNet resize target"))?;
                let x = nearest_like(op, &h.0, &target.0)?;
                h = ctx.conv(op, conv, &x, h.1, 3)?;
            }
        }
        let y = self.norm.forward(op, ctx, &h.0, h.1)?;
        let y = Activation::Silu.forward(op, y)?;
        let (prediction, width) = ctx.conv(op, &self.output, &y, h.1, 3)?;
        if width != self.output_channels {
            return Err(invalid(
                "denoiser output width differs from prediction channels",
            ));
        }
        Ok(prediction)
    }
}

impl UnetEncoder {
    fn encode(
        &self,
        op: &mut OpBuilder<'_>,
        cond: &Condition<'_>,
        sample: &Value,
        condition: Option<&Value>,
    ) -> Result<(Vec<Map>, Map)> {
        let ctx = cond.ctx;
        let mut h = ctx.conv(op, &self.input, sample, self.channels, 3)?;
        if let Some(condition) = condition {
            h.0 = op.add(&h.0, condition)?;
        }
        let mut skips = vec![h.clone()];
        for stage in &self.down {
            for layer in &stage.layers {
                h = cond.apply(op, layer, h)?;
                skips.push(h.clone());
            }
            if let Some(conv) = &stage.transition {
                if conv.stride != 2
                    || conv.padding != 1
                    || conv.groups != 1
                    || !ctx
                        .tensors
                        .get(&conv.weight)
                        .is_some_and(|w| w.logical_shape.get(2..) == Some(&[3, 3]))
                {
                    return Err(invalid(format!(
                        "{} requires a stride-two padded 3x3 downsampler",
                        conv.weight
                    )));
                }
                h = conv.forward_typed(op, ctx.tensors, &h.0, h.1, ctx.dtype)?;
                skips.push(h.clone());
            }
        }
        for layer in &self.middle {
            h = cond.apply(op, layer, h)?;
        }
        Ok((skips, h))
    }
}

/// Project the input image once and reuse its features across all timesteps.
pub struct ControlEmbedding {
    pub layers: Vec<SpatialProjection>,
    pub output: SpatialProjection,
}

impl ControlEmbedding {
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        image: &Value,
    ) -> Result<Value> {
        let mut h = (image.clone(), 3);
        for layer in &self.layers {
            h = layer.forward_typed(op, ctx.tensors, &h.0, h.1, ctx.dtype)?;
            h.0 = Activation::Silu.forward(op, h.0)?;
        }
        Ok(ctx.conv(op, &self.output, &h.0, h.1, 3)?.0)
    }
}

pub struct ControlNet {
    pub encoder: UnetEncoder,
    pub projections: Vec<SpatialProjection>,
}

impl ControlNet {
    /// Outputs follow the encoder's skip order, then the middle block.
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        sample: &Value,
        timestep: Value,
        text: &Value,
        condition: &Value,
    ) -> Result<Vec<Value>> {
        let time = self.encoder.time.forward(op, timestep)?;
        let cond = Condition {
            clips: None,
            ctx,
            time: Activation::Silu.forward(op, time)?,
            contexts: &[EncoderContext::from(text)],
        };
        let (skips, mid) = self.encoder.encode(op, &cond, sample, Some(condition))?;
        if skips.len() + 1 != self.projections.len() {
            return Err(invalid(
                "provide a projection for each skip and the middle block",
            ));
        }
        skips
            .into_iter()
            .chain([mid])
            .zip(&self.projections)
            .map(|((value, width), projection)| {
                let (delta, channels) = ctx.conv(op, projection, &value, width, 1)?;
                if channels != width {
                    return Err(invalid("control projection must preserve skip channels"));
                }
                Ok(delta)
            })
            .collect()
    }
}
