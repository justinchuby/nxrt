//! Joint text and image attention for flow transformers.
use super::invalid;
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    functional::{SdpaLayout, SdpaOptions, sdpa},
    models::dense::{Rotary, RotaryLayout},
    nn::{Linear, RmsNorm},
};
use nxrt_ir::{Attribute, DataType};

/// Image tokens follow the text in raster order.
#[derive(Clone, Copy)]
pub struct JointGrid<const N: usize = 3> {
    pub batch: usize,
    pub text: usize,
    pub rows: usize,
    pub columns: usize,
    pub heads: usize,
    /// Channel counts for rows and columns, optionally prefixed by frame and followed by text.
    pub axes: [usize; N],
}

/// Three-axis rotary coordinate conventions for a joint text and image sequence.
#[derive(Clone, Copy)]
pub enum JointPositions {
    StationaryText,
    /// Text advances on all axes from half the longer grid side.
    CenteredImage,
    /// Text starts at zero and the image freezes time at the text length.
    CenteredAfterText,
    DiagonalText,
    /// Image tokens start at (1, text length, text length).
    SequentialModalities,
}

pub struct JointAttention {
    mask: Option<Value>,
    phases: Option<[Value; 2]>,
    heads: usize,
    width: i64,
}

impl<const N: usize> JointGrid<N> {
    /// Build one shared phase table for all dual and single stream blocks.
    pub fn attention(self, op: &mut OpBuilder<'_>, dtype: DataType) -> Result<JointAttention> {
        self.positioned_attention(op, dtype, 10000., JointPositions::StationaryText)
    }
    fn positioned_attention(
        self,
        op: &mut OpBuilder<'_>,
        dtype: DataType,
        base: f64,
        positions: JointPositions,
    ) -> Result<JointAttention> {
        let Self {
            text,
            rows,
            columns,
            ..
        } = self;
        if N < 2 || [text, rows, columns].contains(&0) {
            return Err(invalid(
                "expected a joint grid with at least two nonempty axes",
            ));
        }
        let sequence = rows
            .checked_mul(columns)
            .and_then(|n| n.checked_add(text))
            .ok_or_else(|| invalid("grid size overflow"))?;
        self.attention_at(op, dtype, base, sequence, |token| {
            let patch = token.saturating_sub(text);
            let coords = match positions {
                JointPositions::CenteredImage | JointPositions::CenteredAfterText => {
                    let after = matches!(positions, JointPositions::CenteredAfterText);
                    if token < text {
                        let start = if after { 0 } else { rows.max(columns) / 2 };
                        [(start + token) as i64; 3]
                    } else {
                        [
                            if after { text as i64 } else { 0 },
                            (patch / columns) as i64 - rows.div_ceil(2) as i64,
                            (patch % columns) as i64 - columns.div_ceil(2) as i64,
                        ]
                    }
                }
                JointPositions::StationaryText if token < text => [0, 0, 0],
                _ if token < text => [0, token as i64, token as i64],
                JointPositions::SequentialModalities => [
                    1,
                    (text + patch / columns) as i64,
                    (text + patch % columns) as i64,
                ],
                _ => [0, (patch / columns) as i64, (patch % columns) as i64],
            };
            let text_index = if token < text { token as i64 } else { 0 };
            if N == 2 {
                [coords[1], coords[2], 0, 0]
            } else {
                [coords[0], coords[1], coords[2], text_index]
            }
        })
    }

    fn attention_at(
        self,
        op: &mut OpBuilder<'_>,
        dtype: DataType,
        base: f64,
        sequence: usize,
        coords: impl Fn(usize) -> [i64; 4],
    ) -> Result<JointAttention> {
        self.continuous_attention(op, dtype, base, sequence, |i| coords(i).map(|x| x as f64))
    }

    /// Distinct row coordinates for each batch sample, shared by all blocks.
    pub(super) fn batched_attention(
        self,
        op: &mut OpBuilder<'_>,
        dtype: DataType,
        base: f64,
        sequence: usize,
        coords: impl Fn(usize, usize) -> [f64; 4],
    ) -> Result<JointAttention> {
        let batch = self.batch;
        let count = batch
            .checked_mul(sequence)
            .ok_or_else(|| invalid("rotary batch overflow"))?;
        let mut attention =
            Self { batch: 1, ..self }.continuous_attention(op, dtype, base, count, |i| {
                coords(i / sequence, i % sequence)
            })?;
        if let Some(phases) = &mut attention.phases {
            for x in phases {
                *x = op.reshape_to(x, &[batch as i64, sequence as i64, -1])?;
            }
        }
        Ok(attention)
    }
    pub(super) fn continuous_attention(
        self,
        op: &mut OpBuilder<'_>,
        dtype: DataType,
        base: f64,
        sequence: usize,
        coords: impl Fn(usize) -> [f64; 4],
    ) -> Result<JointAttention> {
        self.phase_attention(op, dtype, [base; N], sequence, coords, |point, i, freq| {
            (point[i] * freq).sin_cos()
        })
    }
    fn phase_attention<T>(
        self,
        op: &mut OpBuilder<'_>,
        dtype: DataType,
        bases: [f64; N],
        sequence: usize,
        coords: impl Fn(usize) -> T,
        phase: impl Fn(&T, usize, f64) -> (f64, f64),
    ) -> Result<JointAttention> {
        if bases.iter().any(|&base| !base.is_finite() || base <= 1.) {
            return Err(invalid("invalid rotary base"));
        }
        let Self {
            batch, heads, axes, ..
        } = self;
        let bad = || {
            invalid(
                "expected positive joint grid extents and even rotary axis widths fitting the graph budget",
            )
        };
        if !matches!(N, 1..=4)
            || [batch, sequence, heads].contains(&0)
            || axes.iter().any(|&d| d == 0 || !d.is_multiple_of(2))
        {
            return Err(bad());
        }
        let width = axes
            .iter()
            .try_fold(0usize, |n, &x| n.checked_add(x))
            .ok_or_else(bad)?;
        [batch, sequence, heads, width, 4]
            .into_iter()
            .try_fold(1usize, |n, d| n.checked_mul(d))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(bad)?;
        op.check_inline_budget(sequence * width * 4)?;
        let mut cos = Vec::with_capacity(sequence * width * 2);
        let mut sin = Vec::with_capacity(sequence * width * 2);
        // Frequencies depend only on the head layout, even for pooled phases.
        let frequencies: [_; N] = std::array::from_fn(|axis| {
            let dim = axes[axis];
            let base = bases[axis];
            (0..dim)
                .step_by(2)
                .map(|index| base.powf(-(index as f64) / dim as f64))
                .collect::<Vec<_>>()
        });
        for token in 0..sequence {
            let point = coords(token);
            for (axis, bank) in frequencies.iter().enumerate() {
                for &freq in bank {
                    let (s, c) = phase(&point, axis, freq);
                    cos.extend((c as f32).to_le_bytes());
                    sin.extend((s as f32).to_le_bytes());
                }
            }
        }
        let [cos, sin] = super::phase_tables(op, dtype, batch, sequence, width, [cos, sin])?;
        Ok(JointAttention {
            phases: Some([cos, sin]),
            mask: None,
            heads,
            width: width as i64,
        })
    }
}

pub enum HeadNorm {
    /// Normalize the complete projected feature axis before splitting heads.
    AcrossRms([RmsNorm; 2]),
    Across(Box<[crate::nn::LayerNorm; 2]>),
    Rms([RmsNorm; 2]),
    Layer(crate::nn::LayerNorm),
    PerHead(Box<[crate::nn::LayerNorm; 2]>),
}
pub struct AttentionStream {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub norms: Option<HeadNorm>,
}

impl JointAttention {
    pub(super) fn without_positions(heads: usize, width: usize) -> Self {
        Self {
            phases: None,
            mask: None,
            heads,
            width: width as i64,
        }
    }
    fn project(
        &self,
        op: &mut OpBuilder<'_>,
        stream: &AttentionStream,
        x: &Value,
    ) -> Result<[Value; 3]> {
        self.project_from(op, stream, x, x)
    }
    fn project_from(
        &self,
        op: &mut OpBuilder<'_>,
        stream: &AttentionStream,
        x: &Value,
        memory: &Value,
    ) -> Result<[Value; 3]> {
        let width = self.width as usize;
        let kv = stream.key.output_width();
        if width == 0
            || stream.query.output_width() != self.heads * width
            || kv == 0
            || kv != stream.value.output_width()
            || !kv.is_multiple_of(width)
            || !self.heads.is_multiple_of(kv / width)
        {
            return Err(invalid(
                "joint projection requires equal K/V widths and whole query groups",
            ));
        }
        let mut project = |linear: &Linear, input: &Value, index: Option<usize>| {
            let y = linear.forward(op, input.clone())?;
            self.prepare(op, y, stream.norms.as_ref(), index)
        };
        Ok([
            project(&stream.query, x, Some(0))?,
            project(&stream.key, memory, Some(1))?,
            project(&stream.value, memory, None)?,
        ])
    }

    fn prepare(
        &self,
        op: &mut OpBuilder<'_>,
        y: Value,
        norms: Option<&HeadNorm>,
        index: Option<usize>,
    ) -> Result<Value> {
        let y = match (norms, index) {
            (Some(HeadNorm::Across(pair)), Some(i)) => pair[i].forward(op, y)?,
            (Some(HeadNorm::AcrossRms(pair)), Some(i)) => pair[i].forward(op, y)?,
            _ => y,
        };
        let y = op.reshape_to(&y, &[0, 0, -1, self.width])?;
        let y = match (norms, index) {
            (Some(HeadNorm::Rms(norm)), Some(i)) => norm[i].forward(op, y)?,
            (Some(HeadNorm::PerHead(pair)), Some(i)) => pair[i].forward(op, y)?,
            (Some(HeadNorm::Layer(norm)), Some(_)) => norm.forward(op, y)?,
            _ => y,
        };
        op.transpose(&y, &[0, 2, 1, 3])
    }
    /// Reuse the phase table for queries covering just the trailing raster.
    fn suffix(&self, op: &mut OpBuilder<'_>, start: i64) -> Result<Self> {
        let [cos, sin] = self
            .phases
            .as_ref()
            .ok_or_else(|| invalid("missing raster phases"))?;
        Ok(Self {
            phases: Some([
                slice(op, cos, start, i64::MAX)?,
                slice(op, sin, start, i64::MAX)?,
            ]),
            mask: None,
            heads: self.heads,
            width: self.width,
        })
    }
    fn rotate(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        self.rotate_layout(op, x, RotaryLayout::AdjacentPairs)
    }
    fn rotate_layout(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        layout: RotaryLayout,
    ) -> Result<Value> {
        let Some([cos, sin]) = &self.phases else {
            return Ok(x.clone());
        };
        let heads = op
            .type_info(x)?
            .and_then(|t| t.shape.get(1)?.as_const())
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| invalid("expected static rotary head count"))?;
        Rotary::apply_phases(op, x, cos, sin, heads, self.width, layout)
    }

    /// When supplied, the independent context projection precedes the main stream.
    /// Otherwise the caller supplies an already joined stream.
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        stream: &AttentionStream,
        x: &Value,
        context: Option<(&AttentionStream, &Value)>,
    ) -> Result<Value> {
        let parts = self.project(op, stream, x)?;
        let prefix = context
            .map(|(text, rows)| self.project(op, text, rows))
            .transpose()?;
        self.join_projected(op, prefix, parts)
    }
    pub(super) fn fused_streams(
        &self,
        op: &mut OpBuilder<'_>,
        streams: [(&Linear, &HeadNorm, Value); 2],
    ) -> Result<Value> {
        let [first, second] = streams;
        let prefix = self.fused_projection(op, first)?;
        let parts = self.fused_projection(op, second)?;
        self.join_projected(op, Some(prefix), parts)
    }
    fn fused_projection(
        &self,
        op: &mut OpBuilder<'_>,
        (qkv, norm, x): (&Linear, &HeadNorm, Value),
    ) -> Result<[Value; 3]> {
        let y = qkv.forward(op, x)?;
        let [q, k, v] = crate::nn::split_last(op, &y, &[self.heads * self.width as usize; 3])?
            .try_into()
            .map_err(|_| invalid("invalid fused projections"))?;
        Ok([
            self.prepare(op, q, Some(norm), Some(0))?,
            self.prepare(op, k, Some(norm), Some(1))?,
            self.prepare(op, v, None, None)?,
        ])
    }
    fn join_projected(
        &self,
        op: &mut OpBuilder<'_>,
        prefix: Option<[Value; 3]>,
        mut parts: [Value; 3],
    ) -> Result<Value> {
        if let Some(prefix) = prefix {
            for (tail, head) in parts.iter_mut().zip(prefix) {
                *tail = op.onnx(
                    "Concat",
                    &[(&head).into(), (&*tail).into()],
                    &[("axis", Attribute::Int(2))],
                )?;
            }
        }
        self.attend_projected(op, parts)
    }
    pub(super) fn split_half_attention(
        &self,
        op: &mut OpBuilder<'_>,
        stream: &AttentionStream,
        x: &Value,
    ) -> Result<Value> {
        let [q, k, v] = self.project(op, stream, x)?;
        let q = self.rotate_layout(op, &q, RotaryLayout::SplitHalves)?;
        let k = self.rotate_layout(op, &k, RotaryLayout::SplitHalves)?;
        self.attend(op, &q, &k, &v, None)
    }
    pub(super) fn with_mask(mut self, mask: Option<Value>) -> Self {
        self.mask = mask;
        self
    }
    fn attend_projected(&self, op: &mut OpBuilder<'_>, [q, k, v]: [Value; 3]) -> Result<Value> {
        let q = self.rotate(op, &q)?;
        let k = self.rotate(op, &k)?;
        self.attend(op, &q, &k, &v, None)
    }
    fn attend(
        &self,
        op: &mut OpBuilder<'_>,
        q: &Value,
        k: &Value,
        v: &Value,
        causal: Option<bool>,
    ) -> Result<Value> {
        let y = sdpa(
            op,
            q,
            k,
            v,
            SdpaOptions {
                layout: SdpaLayout::ExplicitHeads,
                mask: self.mask.as_ref(),
                scale: None,
                right_aligned_causal: causal,
            },
        )?;
        self.merge_heads(op, &y)
    }

    fn merge_heads(&self, op: &mut OpBuilder<'_>, y: &Value) -> Result<Value> {
        let y = op.transpose(y, &[0, 2, 1, 3])?;
        op.reshape_to(&y, &[0, 0, self.heads as i64 * self.width])
    }
}

use super::{
    TimeEmbedding,
    patch::{affine, modulate, residual, selected_modulation},
};
use crate::{
    builder::{GraphBuilder, Limits},
    nn::{Activation, split_last},
};
use nxrt_ir::Graph;

pub enum FlowActivation {
    GeluTanh,
    SwiGlu,
    SwiGluGateFirst,
}
impl FlowActivation {
    pub(super) fn apply(&self, op: &mut OpBuilder<'_>, x: Value, width: usize) -> Result<Value> {
        match self {
            Self::GeluTanh => Activation::GeluTanh.forward(op, x),
            Self::SwiGlu | Self::SwiGluGateFirst => {
                let [up, gate]: [Value; 2] = split_last(op, &x, &[width, width])?
                    .try_into()
                    .map_err(|_| invalid("expected value and gate"))?;
                if matches!(self, Self::SwiGluGateFirst) {
                    Activation::Silu.gated(op, up, gate)
                } else {
                    Activation::Silu.gated(op, gate, up)
                }
            }
        }
    }
}

pub struct DualStream<M = Linear> {
    pub modulation: M,
    pub attention: AttentionStream,
    pub output: Linear,
    pub up: Linear,
    pub down: Linear,
}
pub struct DualBlock<M = Linear> {
    pub text: DualStream<M>,
    pub image: DualStream<M>,
}
pub struct SingleBlock<M = Linear> {
    pub modulation: M,
    pub attention: AttentionStream,
    pub up: Linear,
    pub output: Linear,
}

/// Inputs that supplement the time embedding of a packed flow model.
pub enum FlowConditioning {
    /// Normalized sigma and optional guidance are scaled by 1000.
    Pooled([Linear; 2]),
    /// Normalized sigma without a pooled embedding.
    Sigma { text_norm: Option<RmsNorm> },
    /// Raw scheduler time. Optional per-block features replace the second
    /// half of the text channels before each attention operation.
    RawTime { captions: Vec<Linear> },
}

/// A reference FP32 compute graph. Parameter layouts and storage types are independent.
pub struct FlowTransformer {
    pub grid: JointGrid,
    pub image: Linear,
    pub text: Linear,
    pub time: TimeEmbedding,
    pub guidance: Option<TimeEmbedding>,
    pub conditioning: FlowConditioning,
    pub activation: FlowActivation,
    pub rotary_base: f64,
    pub positions: JointPositions,
    pub dual: Vec<DualBlock>,
    pub single: Vec<SingleBlock>,
    pub final_modulation: Linear,
    pub output: Linear,
}

const F: DataType = DataType::Float32;

fn slice(op: &mut OpBuilder<'_>, x: &Value, start: i64, end: i64) -> Result<Value> {
    slice_axis(op, x, start, end, 1)
}
pub(super) fn slice_axis(
    op: &mut OpBuilder<'_>,
    x: &Value,
    start: i64,
    end: i64,
    axis: i64,
) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            x.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[axis]),
        ],
        &[],
    )
}

impl<M> DualStream<M> {
    fn finish(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        attention: Value,
        params: [Value; 6],
        activation: &FlowActivation,
        parallel: Option<(Value, Value)>,
    ) -> Result<Value> {
        let gate = &params[2];
        let y = self.output.forward(op, attention)?;
        let mut x = residual(op, &x, gate, y)?;
        if let Some((gate, y)) = parallel {
            x = residual(op, &x, &gate, y)?;
        }
        self.feed_forward(op, x, params, activation)
    }
    fn feed_forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        params: [Value; 6],
        activation: &FlowActivation,
    ) -> Result<Value> {
        let [_, _, _, shift, scale, ff_gate] = params;
        let norm = affine(op, &x, &shift, &scale, 1e-6)?;
        let y = self.up.forward(op, norm)?;
        let y = activation.apply(op, y, self.down.input_width())?;
        let y = self.down.forward(op, y)?;
        residual(op, &x, &ff_gate, y)
    }
}

fn sequence_extent(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    op.onnx(
        "Shape",
        &[x.into()],
        &[("start", Attribute::Int(1)), ("end", Attribute::Int(2))],
    )
}

// One text boundary is shared by every block in a joint sequence.
#[derive(Clone, Copy)]
enum TextBoundary<'a> {
    Fixed(i64),
    Runtime(&'a Value),
}
impl From<i64> for TextBoundary<'_> {
    fn from(n: i64) -> Self {
        Self::Fixed(n)
    }
}
impl TextBoundary<'_> {
    fn part(self, op: &mut OpBuilder<'_>, x: &Value, prefix: bool) -> Result<Value> {
        let bound = match self {
            Self::Fixed(n) => {
                return if prefix {
                    slice(op, x, 0, n)
                } else {
                    slice(op, x, n, i64::MAX)
                };
            }
            Self::Runtime(v) => Input::Value(v),
        };
        let (begin, end) = if prefix {
            (Input::Ints(&[0]), bound)
        } else {
            (bound, Input::Ints(&[i64::MAX]))
        };
        op.onnx("Slice", &[x.into(), begin, end, Input::Ints(&[1])], &[])
    }
}

// A subsequent joint layer consumes both streams. An image-only readout
// still requires the caption for attention, including optional cross attention.
enum CaptionStep {
    Update([Value; 6]),
    Read([Value; 2]),
}
impl CaptionStep {
    fn project(
        op: &mut OpBuilder<'_>,
        linear: &Linear,
        cond: &Value,
        d: usize,
        terminal: bool,
    ) -> Result<Self> {
        if terminal {
            Ok(Self::Read(selected_modulation(
                op,
                linear,
                cond,
                d,
                6,
                [0, 1],
            )?))
        } else {
            Ok(Self::Update(modulate(op, linear, cond, d)?))
        }
    }
}

impl<M> DualBlock<M> {
    fn forward<'a>(
        &self,
        op: &mut OpBuilder<'_>,
        attention: &JointAttention,
        [text, image]: [Value; 2],
        [t, i]: [[Value; 6]; 2],
        split: impl Into<TextBoundary<'a>>,
        activation: &FlowActivation,
    ) -> Result<[Value; 2]> {
        self.conditioned(
            op,
            attention,
            [text, image],
            (CaptionStep::Update(t), i),
            (split.into(), None),
            activation,
        )
    }
    fn conditioned(
        &self,
        op: &mut OpBuilder<'_>,
        attention: &JointAttention,
        [text, image]: [Value; 2],
        (step, i): (CaptionStep, [Value; 6]),
        (split, cross): (TextBoundary<'_>, Option<caption::CaptionQuery<'_>>),
        activation: &FlowActivation,
    ) -> Result<[Value; 2]> {
        let t: &[Value] = match &step {
            CaptionStep::Update(t) => t,
            CaptionStep::Read(t) => t,
        };
        let a = affine(op, &text, &t[0], &t[1], 1e-6)?;
        let z = affine(op, &image, &i[0], &i[1], 1e-6)?;
        let joined = attention.forward(
            op,
            &self.image.attention,
            &z,
            Some((&self.text.attention, &a)),
        )?;
        let text = match step {
            CaptionStep::Update(t) => {
                let left = split.part(op, &joined, true)?;
                self.text.finish(op, text, left, t, activation, None)?
            }
            CaptionStep::Read(_) => text,
        };
        let right = split.part(op, &joined, false)?;
        let image = if let Some(cross) = cross {
            let y = self.image.output.forward(op, right)?;
            let x = residual(op, &image, &i[2], y.clone())?;
            let extra = cross.forward(op, &y, &a)?;
            let x = op.add(&x, &extra)?;
            self.image.feed_forward(op, x, i, activation)?
        } else {
            self.image.finish(op, image, right, i, activation, None)?
        };
        Ok([text, image])
    }
}

impl<M> SingleBlock<M> {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        attention: &JointAttention,
        x: Value,
        [shift, scale, gate]: [Value; 3],
        activation: &FlowActivation,
    ) -> Result<Value> {
        self.conditioned(op, attention, x, [shift, scale, gate], activation, None)
    }
    fn conditioned(
        &self,
        op: &mut OpBuilder<'_>,
        attention: &JointAttention,
        x: Value,
        [shift, scale, gate]: [Value; 3],
        activation: &FlowActivation,
        cross: Option<caption::CaptionQuery<'_>>,
    ) -> Result<Value> {
        let norm = affine(op, &x, &shift, &scale, 1e-6)?;
        let attended = attention.forward(op, &self.attention, &norm, None)?;
        let attended = if let Some(cross) = cross {
            cross.add_to_raster(op, &attended, &norm)?
        } else {
            attended
        };
        let up = self.up.forward(op, norm)?;
        let up = activation.apply(op, up, self.up.input_width() * 4)?;
        let joined = op.onnx(
            "Concat",
            &[(&attended).into(), (&up).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let y = self.output.forward(op, joined)?;
        residual(op, &x, &gate, y)
    }
}

fn time_condition(
    g: &mut GraphBuilder,
    images: nxrt_ir::Dim,
    prompts: usize,
    embedding: &TimeEmbedding,
    guidance: Option<&TimeEmbedding>,
    normalized: bool,
) -> Result<Value> {
    let time = g.input("timestep", F, vec![images])?;
    let guidance = guidance
        .map(|layer| {
            g.input("guidance", F, vec![prompts.into()])
                .map(|x| (layer, x))
        })
        .transpose()?;
    let op = &mut g.ops();
    let mut embed = |layer: &TimeEmbedding, x: Value| {
        let scaled = if normalized {
            op.onnx("Mul", &[(&x).into(), Input::F32(1000.)], &[])?
        } else {
            x
        };
        layer.forward(op, scaled)
    };
    let mut cond = embed(embedding, time)?;
    if let Some((layer, v)) = guidance {
        let extra = embed(layer, v)?;
        cond = op.add(&cond, &extra)?;
    }
    Ok(cond)
}

impl FlowTransformer {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let grid = self.grid;
        let attention =
            grid.positioned_attention(&mut g.ops(), F, self.rotary_base, self.positions)?;
        self.build_graph(
            g,
            attention,
            grid.batch.into(),
            (grid.rows * grid.columns).into(),
        )
    }

    /// Compute the stationary-text rotary tables in the request's packing graph.
    /// One text row conditions every image in the request. Pack takes the validated batch size.
    /// Only the denoiser consumes the learned parameters. All steps share the tables.
    pub fn build_spatial(
        &self,
        limits: Limits,
        spatial: super::policy::LatentShape,
    ) -> Result<(Graph, Graph)> {
        let JointGrid {
            batch,
            text,
            heads,
            axes,
            ..
        } = self.grid;
        let super::policy::LatentShape::Packed {
            batch: samples,
            width: channels,
            ..
        } = spatial.packed()?
        else {
            return Err(invalid("expected packed patches"));
        };
        if samples != batch || channels != self.image.input_width() {
            return Err(invalid(
                "packed latent batch or channel count does not match the transformer",
            ));
        }
        let width = axes
            .iter()
            .try_fold(0usize, |a, &b| a.checked_add(b))
            .ok_or_else(|| invalid("rotary width overflow"))?;
        if !matches!(self.positions, JointPositions::StationaryText)
            || [batch, text, heads].contains(&0)
            || !self.rotary_base.is_finite()
            || self.rotary_base <= 1.
            || axes.iter().any(|d| *d == 0 || !d.is_multiple_of(2))
            || width
                .checked_mul(heads)
                .is_none_or(|d| d != self.image.output_width())
        {
            return Err(invalid(
                "expected stationary text and even rotary axes matching the hidden width",
            ));
        }
        let mut pack = GraphBuilder::new(limits);
        let grid = spatial.pack_into(&mut pack)?;
        let images = pack.input("batch", DataType::Int64, vec![])?;
        let length = pack.input("text_length", DataType::Int64, vec![])?;
        let mut op = pack.ops();
        op.check_inline_budget(
            width
                .checked_mul(6)
                .ok_or_else(|| invalid("rotary budget overflow"))?,
        )?;
        let rows = op.onnx("Gather", &[(&grid).into(), Input::I64(0)], &[])?;
        let cols = op.onnx("Gather", &[(&grid).into(), Input::I64(1)], &[])?;
        let count = op.mul(&rows, &cols)?;
        let prefix = op.onnx("Sub", &[Input::I64(0), (&length).into()], &[])?;
        let index = op.onnx(
            "Range",
            &[(&prefix).into(), (&count).into(), Input::I64(1)],
            &[],
        )?;
        let image = op.onnx("Greater", &[(&index).into(), Input::I64(0)], &[])?;
        let patch = op.onnx(
            "Where",
            &[(&image).into(), (&index).into(), Input::I64(0)],
            &[],
        )?;
        let y = op.onnx("Div", &[(&patch).into(), (&cols).into()], &[])?;
        let x = op.onnx("Mod", &[(&patch).into(), (&cols).into()], &[])?;
        let zero = op.onnx("Mul", &[(&patch).into(), Input::I64(0)], &[])?;
        let coords = [zero, y, x]
            .iter()
            .map(|v| op.reshape_to(v, &[1, -1, 1]))
            .collect::<Result<Vec<_>>>()?;
        let positions = op.onnx(
            "Concat",
            &coords.iter().map(Input::from).collect::<Vec<_>>(),
            &[("axis", Attribute::Int(2))],
        )?;
        let mut channels = Vec::with_capacity(width / 2);
        let mut frequencies = Vec::with_capacity(width / 2);
        for (axis, d) in axes.into_iter().enumerate() {
            for idx in (0..d).step_by(2) {
                channels.push(axis as i64);
                frequencies.push(self.rotary_base.powf(-(idx as f64) / d as f64) as f32);
            }
        }
        let phases = indexed_phases(&mut op, &positions, &channels, frequencies.into_iter())?;
        // Gather the shared phase row once per image, outside the sampling loop.
        let rows = op.onnx(
            "Range",
            &[Input::I64(0), (&images).into(), Input::I64(1)],
            &[],
        )?;
        let indices = op.onnx("Mul", &[(&rows).into(), Input::I64(0)], &[])?;
        let mut g = GraphBuilder::new(limits);
        let batch = g.symbol("batch")?;
        let sequence = g.symbol("joint_tokens")?;
        let mut bind = |name: &str, phase: &Value| -> Result<Value> {
            let value = pack
                .ops()
                .onnx("Gather", &[phase.into(), (&indices).into()], &[])?;
            pack.output(name, &value)?;
            g.input(name, F, vec![batch, sequence, (width / 2).into()])
        };
        let phases = [bind("cos", &phases[0])?, bind("sin", &phases[1])?];
        let attention = JointAttention {
            phases: Some(phases),
            mask: None,
            heads,
            width: width as i64,
        };
        let patches = g.symbol("patches")?;
        Ok((
            self.build_graph(g, attention, batch, patches)?,
            pack.finish()?,
        ))
    }

    fn build_graph(
        &self,
        mut g: GraphBuilder,
        attention: JointAttention,
        batch: nxrt_ir::Dim,
        patches: nxrt_ir::Dim,
    ) -> Result<Graph> {
        let grid = self.grid;
        let width = attention.heads * attention.width as usize;
        if self.dual.is_empty()
            || self.image.output_width() != width
            || self.text.output_width() != width
            || self.output.output_width() != self.image.input_width()
        {
            return Err(invalid(
                "flow transformer requires matching stream widths, packed channels and dual blocks",
            ));
        }
        let dynamic = matches!(patches, nxrt_ir::Dim::Symbolic(_));
        // The first dual block broadcasts shared text through per-image modulation.
        let b = if dynamic { 1 } else { grid.batch };
        let text_dim = if dynamic {
            g.symbol("text_tokens")?
        } else {
            grid.text.into()
        };
        let image = g.input(
            "sample",
            F,
            vec![batch, patches, self.image.input_width().into()],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), text_dim, self.text.input_width().into()],
        )?;
        let (pooled, captions) = match &self.conditioning {
            FlowConditioning::Sigma { .. } => (None, None),
            FlowConditioning::Pooled(layers) => (
                Some((
                    layers,
                    g.input(
                        "pooled_projections",
                        F,
                        vec![b.into(), layers[0].input_width().into()],
                    )?,
                )),
                None,
            ),
            FlowConditioning::RawTime { captions } if captions.is_empty() => (None, None),
            FlowConditioning::RawTime { captions } => {
                let dim = captions[0].input_width();
                if captions.len() != self.dual.len() + self.single.len()
                    || captions
                        .iter()
                        .any(|p| p.input_width() != dim || p.output_width() != width / 2)
                {
                    return Err(invalid(
                        "expected one matching caption projection per block",
                    ));
                }
                (
                    None,
                    Some((
                        captions,
                        g.input(
                            "text_encoder_layers",
                            F,
                            vec![
                                captions.len().into(),
                                b.into(),
                                grid.text.into(),
                                dim.into(),
                            ],
                        )?,
                    )),
                )
            }
        };
        let mut cond = time_condition(
            &mut g,
            batch,
            b,
            &self.time,
            self.guidance.as_ref(),
            !matches!(self.conditioning, FlowConditioning::RawTime { .. }),
        )?;
        let op = &mut g.ops();
        let mut image = self.image.forward(op, image)?;
        let text = match &self.conditioning {
            FlowConditioning::Sigma {
                text_norm: Some(norm),
            } => norm.forward(op, text)?,
            _ => text,
        };
        let mut text = self.text.forward(op, text)?;
        if let Some((layers, pooled)) = pooled {
            let pooled = layers[0].forward(op, pooled)?;
            let pooled = Activation::Silu.forward(op, pooled)?;
            let pooled = layers[1].forward(op, pooled)?;
            cond = op.add(&cond, &pooled)?;
        }
        let cond = Activation::Silu.forward(op, cond)?;
        let length;
        let split = if dynamic {
            length = sequence_extent(op, &text)?;
            TextBoundary::Runtime(&length)
        } else {
            TextBoundary::Fixed(grid.text as i64)
        };
        let inject = |op: &mut OpBuilder<'_>, text: Value, index: usize| -> Result<Value> {
            let Some((layers, states)) = &captions else {
                return Ok(text);
            };
            let features = op.onnx("Gather", &[states.into(), Input::I64(index as i64)], &[])?;
            let caption = layers[index].forward(op, features)?;
            let left = op.onnx(
                "Slice",
                &[
                    (&text).into(),
                    Input::Ints(&[0]),
                    Input::Ints(&[(width / 2) as i64]),
                    Input::Ints(&[2]),
                ],
                &[],
            )?;
            op.onnx(
                "Concat",
                &[(&left).into(), (&caption).into()],
                &[("axis", Attribute::Int(2))],
            )
        };
        for (index, block) in self.dual.iter().enumerate() {
            text = inject(op, text, index)?;
            let terminal = self.single.is_empty() && index + 1 == self.dual.len();
            let t = CaptionStep::project(op, &block.text.modulation, &cond, width, terminal)?;
            let i = modulate::<6>(op, &block.image.modulation, &cond, width)?;
            [text, image] = block.conditioned(
                op,
                &attention,
                [text, image],
                (t, i),
                (split, None),
                &self.activation,
            )?;
        }
        let image = if self.single.is_empty() {
            image
        } else {
            let join = |op: &mut OpBuilder<'_>, text: &Value, image: &Value| {
                op.onnx(
                    "Concat",
                    &[text.into(), image.into()],
                    &[("axis", Attribute::Int(1))],
                )
            };
            text = inject(op, text, self.dual.len())?;
            let mut x = join(op, &text, &image)?;
            for (index, block) in self.single.iter().enumerate() {
                if captions.is_some() && index > 0 {
                    let prefix = split.part(op, &x, true)?;
                    let tail = split.part(op, &x, false)?;
                    let prefix = inject(op, prefix, self.dual.len() + index)?;
                    x = join(op, &prefix, &tail)?;
                }
                let params = modulate(op, &block.modulation, &cond, width)?;
                x = block.forward(op, &attention, x, params, &self.activation)?;
            }
            split.part(op, &x, false)?
        };
        // The output modulation stores scale first, unlike the block projections.
        let [scale, shift] = modulate(op, &self.final_modulation, &cond, width)?;
        let image = affine(op, &image, &shift, &scale, 1e-6)?;
        let prediction = self.output.forward(op, image)?;
        g.output("noise_pred", &prediction)?;
        g.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{GraphBuilder, Limits};
    use nxrt_session::{InferenceSession, Tensor};
    use std::sync::Arc;

    #[test]
    fn text_is_stationary_and_each_image_axis_restarts_frequencies() {
        check_grid(false);
        check_grid(true);
    }

    fn check_grid(spatial: bool) {
        let grid = JointGrid {
            batch: 2,
            text: 2,
            rows: 2,
            columns: 3,
            heads: 1,
            axes: [2, 4, 2],
        };
        let mut g = GraphBuilder::new(Limits {
            max_nodes: 32,
            max_inline_bytes: 1024,
        });
        let f = DataType::Float32;
        let x = g
            .input("x", f, vec![2.into(), 1.into(), 8.into(), 8.into()])
            .unwrap();
        let mut op = g.ops();
        for bad in [
            JointGrid {
                axes: [1, 2, 2],
                ..grid
            },
            JointGrid {
                rows: usize::MAX,
                ..grid
            },
            JointGrid {
                columns: 100,
                ..grid
            },
        ] {
            assert!(bad.attention(&mut op, f).is_err());
        }
        let attn = if spatial {
            JointGrid {
                batch: grid.batch,
                text: grid.text,
                rows: grid.rows,
                columns: grid.columns,
                heads: grid.heads,
                axes: [4, 4],
            }
            .attention(&mut op, f)
        } else {
            grid.attention(&mut op, f)
        };
        let y = attn.unwrap().rotate(&mut op, &x).unwrap();
        g.output("y", &y).unwrap();
        let mut session = InferenceSession::builder()
            .model_graph(
                g.finish().unwrap(),
                Arc::new(nxrt_loader::WeightStore::new()),
            )
            .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        let input = Tensor::from_f32(&[2, 1, 8, 8], &[1., 0.].repeat(64)).unwrap();
        let out = session.run(&[("x", &input)]).unwrap();
        for (i, row) in out[0].to_vec_f32().chunks_exact(8).enumerate() {
            let (r, c) = [
                (0., 0.),
                (0., 0.),
                (0., 0.),
                (0., 1.),
                (0., 2.),
                (1., 0.),
                (1., 1.),
                (1., 2.),
            ][i % 8];
            let angles = if spatial {
                [r, r * 0.01, c, c * 0.01]
            } else {
                [0f32, r, r * 0.01, c]
            };
            for (pair, angle) in row.chunks_exact(2).zip(angles) {
                assert!(
                    (pair[0] - angle.cos()).abs() < 1e-6 && (pair[1] - angle.sin()).abs() < 1e-6
                );
            }
        }
    }
}

pub mod fused;
pub mod prefix;

pub mod multimodal;

pub mod registers;

pub mod shared;

pub mod distilled;

mod caption;
pub mod refined;
pub mod video;
pub use caption::CaptionAttention;
pub mod prior;
pub mod skip;

pub mod length;

/// Select one coordinate per frequency for a batch of [B, S, axes] positions.
fn indexed_phases(
    op: &mut OpBuilder<'_>,
    positions: &Value,
    axes: &[i64],
    frequencies: impl Iterator<Item = f32>,
) -> Result<[Value; 2]> {
    let pos = op.onnx(
        "Gather",
        &[positions.into(), Input::Ints(axes)],
        &[("axis", Attribute::Int(2))],
    )?;
    let pos = op.cast(&pos, F)?;
    let bytes = frequencies.flat_map(f32::to_le_bytes).collect();
    let freq = op.constant(&nxrt_ir::TensorData::from_raw(F, vec![axes.len()], bytes))?;
    let phase = op.mul(&pos, &freq)?;
    Ok([op.unary("Cos", &phase)?, op.unary("Sin", &phase)?])
}

pub mod prefix_kv;

/// Unpack rows whose feature axis stores channels before patch coordinates.
fn restore_chw(
    op: &mut OpBuilder<'_>,
    y: &Value,
    [h, w]: [i64; 2],
    c: i64,
    [ph, pw]: [i64; 2],
) -> Result<Value> {
    let y = op.reshape_to(y, &[0, h, w, c, ph, pw])?;
    let y = op.transpose(&y, &[0, 3, 1, 4, 2, 5])?;
    op.reshape_to(&y, &[0, c, h * ph, w * pw])
}

fn caption_visibility(op: &mut OpBuilder<'_>, mask: &Value, images: usize) -> Result<Value> {
    let mask = op.onnx(
        "Pad",
        &[
            mask.into(),
            Input::Ints(&[0, 0, 0, images as i64]),
            Input::F32(1.),
        ],
        &[],
    )?;
    let mask = op.cast(&mask, DataType::Bool)?;
    super::unsqueeze(op, &mask, &[1, 2])
}
pub mod choice;
pub mod interleaved;
pub mod layered;
pub mod layered_moe;

fn join(op: &mut OpBuilder<'_>, a: &Value, b: &Value) -> Result<Value> {
    op.onnx(
        "Concat",
        &[a.into(), b.into()],
        &[("axis", Attribute::Int(1))],
    )
}

fn scaled(op: &mut OpBuilder<'_>, x: &Value, s: &Value) -> Result<Value> {
    let s = op.onnx("Add", &[s.into(), Input::F32(1.)], &[])?;
    op.mul(x, &s)
}
pub mod learned_video;

pub mod adaptive_video;
pub mod pathways;
