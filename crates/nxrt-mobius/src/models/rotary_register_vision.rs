//! Pre-normalized patch encoder with patch-center rotary attention and learned prefix tokens.

use super::spatial_conv::shaped_parameter;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::{LinearWeights, TensorBinding},
    nn::{Activation, LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::{collections::BTreeMap, f32::consts::TAU};

const DTYPE: DataType = DataType::Float32;

pub struct RotaryVisionGeometry {
    image: [usize; 2],
    patch: [usize; 2],
    channels: usize,
    hidden: usize,
    heads: usize,
    registers: usize,
    grid: [usize; 2],
    patches: usize,
    tokens: usize,
    head_dim: usize,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("patch-center rotary image encoder: {message}"))
}

impl RotaryVisionGeometry {
    /// Validate one static NCHW image geometry; image and patch order is `[height, width]`.
    pub fn new(
        image: [usize; 2],
        patch: [usize; 2],
        channels: usize,
        hidden: usize,
        heads: usize,
        registers: usize,
    ) -> Result<Self> {
        if image
            .into_iter()
            .zip(patch)
            .any(|(i, p)| i == 0 || p == 0 || !i.is_multiple_of(p) || i64::try_from(i).is_err())
            || channels == 0
            || i64::try_from(channels).is_err()
            || hidden == 0
            || i64::try_from(hidden).is_err()
            || heads == 0
            || !hidden.is_multiple_of(heads)
            || !(hidden / heads).is_multiple_of(4)
            || registers == 0
        {
            return Err(invalid(format!(
                "image {image:?}, patch {patch:?}, channels {channels}, hidden {hidden}, heads {heads}, registers {registers}: use a positive divisible patch grid, a positive register count, and a head width divisible by four rotary channels per frequency"
            )));
        }
        let grid = [image[0] / patch[0], image[1] / patch[1]];
        let patches = grid[0]
            .checked_mul(grid[1])
            .ok_or_else(|| invalid("patch grid overflows; use a smaller configured image"))?;
        let tokens = patches
            .checked_add(registers)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("prefix plus patch sequence overflows; use fewer tokens"))?;
        if tokens
            .checked_mul(tokens)
            .and_then(|n| n.checked_mul(heads))
            .is_none_or(|n| n > 64 * 1024 * 1024)
        {
            return Err(invalid(format!(
                "{tokens} tokens across {heads} heads exceed the 64 Mi-element attention score limit; use a smaller configured patch grid"
            )));
        }
        Ok(Self {
            image,
            patch,
            channels,
            hidden,
            heads,
            registers,
            grid,
            patches,
            tokens,
            head_dim: hidden / heads,
        })
    }

    /// The feature route reports fixed `(width, height)`.
    pub fn pixel_dimensions(&self) -> (usize, usize) {
        (self.image[1], self.image[0])
    }
}

pub struct RotaryVisionLayer {
    pub attention_norm: [String; 2],
    pub query: LinearWeights,
    pub key: LinearWeights,
    pub value: LinearWeights,
    pub attention_output: LinearWeights,
    pub attention_scale: String,
    pub ff_norm: [String; 2],
    pub up: LinearWeights,
    pub gate: Option<LinearWeights>,
    pub down: LinearWeights,
    pub ff_scale: String,
}

pub struct RotaryRegisterVision {
    pub geometry: RotaryVisionGeometry,
    pub intermediate: usize,
    pub epsilon: f32,
    pub theta: f32,
    pub activation: Activation,
    pub patch_weight: String,
    pub patch_bias: String,
    pub class_token: String,
    pub register_tokens: String,
    pub final_norm: [String; 2],
    pub layers: Vec<RotaryVisionLayer>,
    pub tensors: BTreeMap<String, TensorBinding>,
}

struct RotaryTables {
    cos: Value,
    sin: Value,
}

fn slice(op: &mut OpBuilder<'_>, x: &Value, axis: i64, start: i64, end: i64) -> Result<Value> {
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

impl RotaryRegisterVision {
    fn parameter(&self, name: &str, dims: &[usize]) -> Result<Parameter> {
        let p = shaped_parameter(&self.tensors, name, dims)?;
        let b = p.binding();
        if b.storage_dtype != DTYPE || b.storage_shape != dims || b.packed_format.is_some() {
            return Err(invalid(format!(
                "parameter {name:?} needs original unpacked {DTYPE:?} storage of shape {dims:?}; supply the original dense weights"
            )));
        }
        Ok(p)
    }

    fn read(&self, op: &mut OpBuilder<'_>, name: &str, dims: &[usize]) -> Result<Value> {
        read_parameter(op, &self.parameter(name, dims)?, DTYPE)
    }

    fn norm(&self, op: &mut OpBuilder<'_>, norm: &[String; 2], x: Value) -> Result<Value> {
        let width = [self.geometry.hidden];
        LayerNorm::new(
            self.parameter(&norm[0], &width)?,
            Some(self.parameter(&norm[1], &width)?),
            self.epsilon,
            DTYPE,
        )?
        .forward(op, x)
    }

    fn linear(
        &self,
        op: &mut OpBuilder<'_>,
        weights: &LinearWeights,
        out_in: [usize; 2],
        x: Value,
    ) -> Result<Value> {
        if weights.scale.is_some() {
            return Err(invalid(format!(
                "projection {:?} declares an unsupported separate output scale; supply the original dense projection",
                weights.weight
            )));
        }
        Linear::new(
            self.parameter(&weights.weight, &out_in)?,
            weights
                .bias
                .as_deref()
                .map(|name| self.parameter(name, &[out_in[0]]))
                .transpose()?,
            DTYPE,
        )?
        .forward(op, x)
    }

    fn patch_tokens(&self, op: &mut OpBuilder<'_>, pixels: &Value) -> Result<Value> {
        let g = &self.geometry;
        let [ph, pw] = g.patch;
        let weight = self.read(op, &self.patch_weight, &[g.hidden, g.channels, ph, pw])?;
        let bias = self.read(op, &self.patch_bias, &[g.hidden])?;
        let patches = op.onnx(
            "Conv",
            &[pixels.into(), (&weight).into(), (&bias).into()],
            &[("strides", Attribute::Ints(vec![ph as i64, pw as i64]))],
        )?;
        let patches = op.reshape_to(&patches, &[1, g.hidden as i64, g.patches as i64])?;
        let patches = op.transpose(&patches, &[0, 2, 1])?;
        let class = self.read(op, &self.class_token, &[1, 1, g.hidden])?;
        let registers = self.read(op, &self.register_tokens, &[1, g.registers, g.hidden])?;
        op.onnx(
            "Concat",
            &[(&class).into(), (&registers).into(), (&patches).into()],
            &[("axis", Attribute::Int(1))],
        )
    }

    fn rotary_tables(
        &self,
        op: &mut OpBuilder<'_>,
        bytes_per_table: usize,
    ) -> Result<RotaryTables> {
        let g = &self.geometry;
        let quarter = g.head_dim / 4;
        let inv_freq: Vec<_> = (0..quarter)
            .map(|i| self.theta.powf(i as f32 / quarter as f32).recip())
            .collect();
        let center = |i, n| (2. * ((i as f32 + 0.5) / n as f32) - 1.) * TAU;
        let mut cos = Vec::with_capacity(bytes_per_table);
        let mut sin = Vec::with_capacity(bytes_per_table);
        for i in 0..g.grid[0] {
            for j in 0..g.grid[1] {
                // The two halves carry identical [vertical frequencies, horizontal frequencies].
                let centers = [center(i, g.grid[0]), center(j, g.grid[1])];
                for position in centers.into_iter().chain(centers) {
                    for &freq in &inv_freq {
                        let angle = position * freq;
                        cos.extend_from_slice(&angle.cos().to_le_bytes());
                        sin.extend_from_slice(&angle.sin().to_le_bytes());
                    }
                }
            }
        }
        let shape = vec![g.patches, g.head_dim];
        Ok(RotaryTables {
            cos: op.constant(&TensorData::from_raw(DTYPE, shape.clone(), cos))?,
            sin: op.constant(&TensorData::from_raw(DTYPE, shape, sin))?,
        })
    }

    fn heads(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let g = &self.geometry;
        let x = op.reshape_to(x, &[1, g.tokens as i64, g.heads as i64, g.head_dim as i64])?;
        op.transpose(&x, &[0, 2, 1, 3])
    }

    fn rotate(&self, op: &mut OpBuilder<'_>, x: &Value, tables: &RotaryTables) -> Result<Value> {
        let g = &self.geometry;
        let prefix = (1 + g.registers) as i64;
        let head_dim = g.head_dim as i64;
        let special = slice(op, x, 2, 0, prefix)?;
        let patches = slice(op, x, 2, prefix, g.tokens as i64)?;
        let lo = slice(op, &patches, 3, 0, head_dim / 2)?;
        let hi = slice(op, &patches, 3, head_dim / 2, head_dim)?;
        let neg = op.unary("Neg", &hi)?;
        let rotated = op.onnx(
            "Concat",
            &[(&neg).into(), (&lo).into()],
            &[("axis", Attribute::Int(3))],
        )?;
        let cos = op.mul(&patches, &tables.cos)?;
        let sin = op.mul(&rotated, &tables.sin)?;
        let patches = op.add(&cos, &sin)?;
        op.onnx(
            "Concat",
            &[(&special).into(), (&patches).into()],
            &[("axis", Attribute::Int(2))],
        )
    }

    fn block(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        block: &RotaryVisionLayer,
        rotary: &RotaryTables,
    ) -> Result<Value> {
        let g = &self.geometry;
        let width = g.hidden;
        let normalized = self.norm(op, &block.attention_norm, x.clone())?;
        let q = self.linear(op, &block.query, [width; 2], normalized.clone())?;
        let k = self.linear(op, &block.key, [width; 2], normalized.clone())?;
        let v = self.linear(op, &block.value, [width; 2], normalized)?;
        let q = self.heads(op, &q)?;
        let k = self.heads(op, &k)?;
        let v = self.heads(op, &v)?;
        let q = self.rotate(op, &q, rotary)?;
        let k = self.rotate(op, &k, rotary)?;
        let kt = op.transpose(&k, &[0, 1, 3, 2])?;
        let scores = op.matmul(&q, &kt)?;
        let scores = op.onnx(
            "Mul",
            &[
                (&scores).into(),
                Input::F32((g.head_dim as f32).sqrt().recip()),
            ],
            &[],
        )?;
        let prob = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let attended = op.matmul(&prob, &v)?;
        let attended = op.transpose(&attended, &[0, 2, 1, 3])?;
        let attended = op.reshape_to(&attended, &[1, g.tokens as i64, width as i64])?;
        let attended = self.linear(op, &block.attention_output, [width; 2], attended)?;
        let scale = self.read(op, &block.attention_scale, &[width])?;
        let attended = op.mul(&attended, &scale)?;
        let x = op.add(&x, &attended)?;

        let normalized = self.norm(op, &block.ff_norm, x.clone())?;
        let up = self.linear(
            op,
            &block.up,
            [self.intermediate, width],
            normalized.clone(),
        )?;
        let activated = if let Some(gate) = &block.gate {
            let gate = self.linear(op, gate, [self.intermediate, width], normalized)?;
            let gate = self.activation.forward(op, gate)?;
            op.mul(&gate, &up)?
        } else {
            self.activation.forward(op, up)?
        };
        let down = self.linear(op, &block.down, [width, self.intermediate], activated)?;
        let scale = self.read(op, &block.ff_scale, &[width])?;
        let down = op.mul(&down, &scale)?;
        op.add(&x, &down)
    }

    /// Emit `pixel_values` to final normalized `hidden_states` and return token count and width.
    pub fn build(&self, limits: Limits) -> Result<(Graph, usize, usize)> {
        let g = &self.geometry;
        if self.layers.is_empty()
            || self.intermediate == 0
            || i64::try_from(self.intermediate).is_err()
            || !self.theta.is_finite()
            || self.theta < 1.
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(format!(
                "need layers, positive feed-forward width and epsilon, and finite rotary base >= 1; got {} layers, width {}, epsilon {}, base {}",
                self.layers.len(),
                self.intermediate,
                self.epsilon,
                self.theta
            )));
        }
        let bytes_per_table = g
            .patches
            .checked_mul(g.head_dim)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .filter(|&n| n <= limits.max_inline_bytes / 2)
            .ok_or_else(|| invalid(format!(
                "patch rotary tables exceed the {}-byte inline constant limit; use a smaller configured patch grid or raise the graph limit",
                limits.max_inline_bytes
            )))?;
        let mut graph = GraphBuilder::new(limits);
        let pixels = graph.input(
            "pixel_values",
            DTYPE,
            vec![
                1usize.into(),
                g.channels.into(),
                g.image[0].into(),
                g.image[1].into(),
            ],
        )?;
        let hidden = graph.ops().with_scope("rotary_vision", |op| {
            let mut hidden = self.patch_tokens(op, &pixels)?;
            let tables = self.rotary_tables(op, bytes_per_table)?;
            for (index, block) in self.layers.iter().enumerate() {
                hidden = op.with_scope(format!("blocks/{index}"), |op| {
                    self.block(op, hidden, block, &tables)
                })?;
            }
            self.norm(op, &self.final_norm, hidden)
        })?;
        graph.output("hidden_states", &hidden)?;
        Ok((graph.finish()?, g.tokens, g.hidden))
    }
}
