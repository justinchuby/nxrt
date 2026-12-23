//! Convolutional stem and relative-bias attention over a fixed square patch grid.
use super::conv_norm::ConvBatchNorm;
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    component::TensorBinding,
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::{collections::BTreeMap, mem::size_of};

/// Row-major queries on the strided subgrid of a square key grid.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SquareQueryGrid {
    side: usize,
    stride: usize,
}

impl SquareQueryGrid {
    pub fn new(side: usize, stride: usize) -> Result<Self> {
        if side == 0 || stride == 0 || side.checked_pow(4).is_none() {
            return Err(invalid(format!(
                "square key grid side {side} and query stride {stride} need positive, representable geometry"
            )));
        }
        Ok(Self { side, stride })
    }

    pub fn query_side(self) -> usize {
        self.side.div_ceil(self.stride)
    }

    pub fn key_rows(self) -> usize {
        self.side * self.side
    }

    pub fn query_rows(self) -> usize {
        self.query_side().pow(2)
    }

    fn query_positions(self) -> impl Iterator<Item = (usize, usize)> {
        let query_side = self.query_side();
        (0..self.query_rows())
            .map(move |q| (q / query_side * self.stride, q % query_side * self.stride))
    }

    /// Two unsigned distances index a row-major `[dy, dx]` table.
    pub fn bias_indices(self) -> impl Iterator<Item = i64> {
        self.query_positions().flat_map(move |(qy, qx)| {
            (0..self.key_rows()).map(move |k| {
                let dy = qy.abs_diff(k / self.side);
                let dx = qx.abs_diff(k % self.side);
                (dy * self.side + dx) as i64
            })
        })
    }

    fn bias_index_tensor(self, op: &mut OpBuilder<'_>) -> Result<Value> {
        let bytes = (self.query_rows() * self.key_rows())
            .checked_mul(size_of::<i64>())
            .ok_or_else(|| invalid("relative-bias index tensor exceeds addressable storage"))?;
        op.check_inline_budget(bytes)?;
        op.constant(&TensorData::from_raw(
            DataType::Int64,
            vec![self.query_rows(), self.key_rows()],
            self.bias_indices().flat_map(i64::to_le_bytes).collect(),
        ))
    }
}

pub struct LinearBatchNorm {
    pub weight: String,
    /// Scale, offset, running mean, running variance.
    pub norm: [String; 4],
}

pub enum SpatialQkv {
    /// Per-head `[query | key | value]` rows with a residual connection.
    Joint(LinearBatchNorm),
    /// Queries use a strided subgrid; per-head `[key | value]` rows use the full grid.
    Subsample {
        stride: usize,
        query: LinearBatchNorm,
        key_value: LinearBatchNorm,
    },
}

pub struct SpatialAttention {
    pub qkv: SpatialQkv,
    pub heads: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub projection: LinearBatchNorm,
    pub output_width: usize,
    pub bias: String,
    /// Optional original explicit canonical index grid.
    pub bias_indices: Option<String>,
}

pub struct ResidualMlp {
    pub up: LinearBatchNorm,
    pub down: LinearBatchNorm,
    pub intermediate_width: usize,
}

pub enum SpatialBlock {
    Attention(Box<SpatialAttention>),
    Mlp(Box<ResidualMlp>),
}

pub struct AttentionSubsampleVision {
    pub channels: usize,
    pub image_side: usize,
    pub stem_side: usize,
    /// Each stem uses its own Conv/BatchNorm parameters; HardSwish follows all but the last.
    pub stem: Vec<ConvBatchNorm>,
    pub blocks: Vec<SpatialBlock>,
    pub epsilon: f32,
    pub tensors: BTreeMap<String, TensorBinding>,
}

pub struct BuiltAttentionSubsampleVision {
    pub graph: Graph,
    pub image_side: usize,
    pub tokens: usize,
    pub hidden_size: usize,
}

fn invalid(message: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("attention-subsampling vision: {message}"))
}

fn dim(n: usize) -> Result<i64> {
    i64::try_from(n)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid(format!("dimension {n} must be positive and fit ONNX Int64")))
}

fn parameter(
    op: &mut OpBuilder<'_>,
    tensors: &BTreeMap<String, TensorBinding>,
    name: &str,
    dtype: DataType,
    shape: &[usize],
) -> Result<Value> {
    let b = tensors
        .get(name)
        .ok_or_else(|| invalid(format!("missing original parameter {name:?}")))?;
    if b.storage_dtype != dtype
        || b.storage_shape != shape
        || b.logical_shape != shape
        || b.packed_format.is_some()
    {
        return Err(invalid(format!(
            "{name:?} needs unpacked {dtype:?} {shape:?}; restore the original storage geometry"
        )));
    }
    op.parameter(&Parameter::new(b.clone()))
}

fn hard_swish(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let gate = op.onnx("Add", &[x.into(), Input::F32(3.)], &[])?;
    let gate = op.onnx(
        "Clip",
        &[(&gate).into(), Input::F32(0.), Input::F32(6.)],
        &[],
    )?;
    let gate = op.onnx("Div", &[(&gate).into(), Input::F32(6.)], &[])?;
    op.mul(x, &gate)
}

struct Parameters<'a> {
    tensors: &'a BTreeMap<String, TensorBinding>,
    epsilon: f32,
}

impl LinearBatchNorm {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        p: &Parameters<'_>,
        x: &Value,
        input_width: usize,
        output_width: usize,
    ) -> Result<Value> {
        let w = parameter(
            op,
            p.tensors,
            &self.weight,
            DataType::Float32,
            &[output_width, input_width],
        )?;
        let rows = op.reshape_to(x, &[-1, dim(input_width)?])?;
        let y = op.matmul_transposed_rhs(&rows, &w)?;
        let [scale, bias, mean, variance] = &self.norm;
        let mut read =
            |key: &str| parameter(op, p.tensors, key, DataType::Float32, &[output_width]);
        let scale = read(scale)?;
        let bias = read(bias)?;
        let mean = read(mean)?;
        let variance = read(variance)?;
        let y = op.onnx(
            "BatchNormalization",
            &[
                (&y).into(),
                (&scale).into(),
                (&bias).into(),
                (&mean).into(),
                (&variance).into(),
            ],
            &[("epsilon", Attribute::Float(p.epsilon))],
        )?;
        op.reshape_to(&y, &[1, -1, dim(output_width)?])
    }
}

fn head_slice(op: &mut OpBuilder<'_>, x: &Value, start: i64, end: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            x.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[3]),
        ],
        &[],
    )
}

impl SpatialAttention {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        p: &Parameters<'_>,
        x: &Value,
        side: usize,
        input_width: usize,
        indices: &mut BTreeMap<SquareQueryGrid, Value>,
    ) -> Result<(Value, usize)> {
        let heads = dim(self.heads)?;
        let key = dim(self.key_width)?;
        let value = dim(self.value_width)?;
        let projected_width = self
            .heads
            .checked_mul(self.value_width)
            .ok_or_else(|| invalid("attention value projection width overflows"))?;
        let combined_width = |key_copies: usize| {
            self.key_width
                .checked_mul(key_copies)
                .and_then(|n| n.checked_add(self.value_width))
                .and_then(|n| n.checked_mul(self.heads))
                .and_then(|n| i64::try_from(n).ok().map(|_| n))
                .ok_or_else(|| invalid("packed attention projection width exceeds ONNX Int64"))
        };
        let (grid, q, k, v, residual) = match &self.qkv {
            SpatialQkv::Joint(joint) => {
                if self.output_width != input_width {
                    return Err(invalid(
                        "joint attention must retain its residual channel width",
                    ));
                }
                let width = combined_width(2)?;
                let packed = joint.forward(op, p, x, input_width, width)?;
                let packed = op.reshape_to(&packed, &[1, -1, heads, key + key + value])?;
                let q = head_slice(op, &packed, 0, key)?;
                let k = head_slice(op, &packed, key, key + key)?;
                let v = head_slice(op, &packed, key + key, key + key + value)?;
                (SquareQueryGrid::new(side, 1)?, q, k, v, true)
            }
            SpatialQkv::Subsample {
                stride,
                query,
                key_value,
            } => {
                let grid = SquareQueryGrid::new(side, *stride)?;
                let bytes = grid
                    .query_rows()
                    .checked_mul(size_of::<i64>())
                    .ok_or_else(|| invalid("query subgrid indices exceed addressable storage"))?;
                op.check_inline_budget(bytes)?;
                let query_rows: Vec<_> = grid
                    .query_positions()
                    .map(|(y, x)| (y * side + x) as i64)
                    .collect();
                let q = op.onnx(
                    "Gather",
                    &[x.into(), Input::Ints(&query_rows)],
                    &[("axis", Attribute::Int(1))],
                )?;
                let width = combined_width(1)?;
                let q = query.forward(op, p, &q, input_width, width - projected_width)?;
                let q = op.reshape_to(&q, &[1, -1, heads, key])?;
                let packed = key_value.forward(op, p, x, input_width, width)?;
                let packed = op.reshape_to(&packed, &[1, -1, heads, key + value])?;
                let k = head_slice(op, &packed, 0, key)?;
                let v = head_slice(op, &packed, key, key + value)?;
                (grid, q, k, v, false)
            }
        };
        let index = if let Some(name) = &self.bias_indices {
            parameter(
                op,
                p.tensors,
                name,
                DataType::Int64,
                &[grid.query_rows(), grid.key_rows()],
            )?
        } else if let Some(index) = indices.get(&grid) {
            index.clone()
        } else {
            let index = grid.bias_index_tensor(op)?;
            indices.insert(grid, index.clone());
            index
        };
        let table = parameter(
            op,
            p.tensors,
            &self.bias,
            DataType::Float32,
            &[self.heads, grid.key_rows()],
        )?;
        let bias = op.onnx(
            "Gather",
            &[(&table).into(), (&index).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let q = op.transpose(&q, &[0, 2, 1, 3])?;
        let kt = op.transpose(&k, &[0, 2, 3, 1])?;
        let v = op.transpose(&v, &[0, 2, 1, 3])?;
        let scores = op.matmul(&q, &kt)?;
        let scale = (self.key_width as f64).sqrt().recip() as f32;
        let scores = op.onnx("Mul", &[(&scores).into(), Input::F32(scale)], &[])?;
        let scores = op.add(&scores, &bias)?;
        let probabilities = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let context = op.matmul(&probabilities, &v)?;
        let context = op.transpose(&context, &[0, 2, 1, 3])?;
        let context = op.reshape_to(&context, &[1, -1, dim(projected_width)?])?;
        let context = hard_swish(op, &context)?;
        let output =
            self.projection
                .forward(op, p, &context, projected_width, self.output_width)?;
        let output = if residual {
            op.add(x, &output)?
        } else {
            output
        };
        Ok((output, grid.query_side()))
    }
}

impl AttentionSubsampleVision {
    pub fn build(&self, limits: Limits) -> Result<BuiltAttentionSubsampleVision> {
        if self.stem.is_empty()
            || self.blocks.is_empty()
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
        {
            return Err(invalid(
                "a stem, spatial blocks and positive finite BatchNorm epsilon are required",
            ));
        }
        dim(self.channels)?;
        dim(self.image_side)?;
        let mut side = self.stem_side;
        let output_side = self.stem.iter().try_fold(self.image_side, |side, conv| {
            if conv.stride == 0 {
                Err(invalid(format!(
                    "stem convolution {:?} needs a positive stride",
                    conv.weight
                )))
            } else {
                Ok(side.div_ceil(conv.stride))
            }
        })?;
        if side != output_side {
            return Err(invalid(format!(
                "stem produces a {output_side}×{output_side} grid, not the declared {side}×{side}; restore the original image and stride geometry"
            )));
        }
        let stem_grid = SquareQueryGrid::new(side, 1)?;
        let p = Parameters {
            tensors: &self.tensors,
            epsilon: self.epsilon,
        };
        let mut graph = GraphBuilder::new(limits);
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![
                1usize.into(),
                self.channels.into(),
                self.image_side.into(),
                self.image_side.into(),
            ],
        )?;
        let (hidden, hidden_size) = graph.ops().with_scope("spatial_encoder", |op| {
            let mut hidden = pixels;
            let mut width = self.channels;
            for (i, conv) in self.stem.iter().enumerate() {
                (hidden, width) = op.with_scope(format!("stem/{i}"), |op| {
                    let (y, width) = conv.forward(op, p.tensors, &hidden, width, p.epsilon)?;
                    let y = if i + 1 == self.stem.len() {
                        y
                    } else {
                        hard_swish(op, &y)?
                    };
                    Ok((y, width))
                })?;
            }
            let hidden_nsc = op.transpose(&hidden, &[0, 2, 3, 1])?;
            hidden = op.reshape_to(&hidden_nsc, &[1, dim(stem_grid.key_rows())?, dim(width)?])?;
            let mut indices = BTreeMap::new();
            for (i, block) in self.blocks.iter().enumerate() {
                hidden = op.with_scope(format!("blocks/{i}"), |op| match block {
                    SpatialBlock::Attention(attention) => {
                        let (output, next_side) =
                            attention.forward(op, &p, &hidden, side, width, &mut indices)?;
                        side = next_side;
                        width = attention.output_width;
                        Ok(output)
                    }
                    SpatialBlock::Mlp(mlp) => {
                        let up = mlp
                            .up
                            .forward(op, &p, &hidden, width, mlp.intermediate_width)?;
                        let up = hard_swish(op, &up)?;
                        let down = mlp
                            .down
                            .forward(op, &p, &up, mlp.intermediate_width, width)?;
                        op.add(&hidden, &down)
                    }
                })?;
            }
            Ok((hidden, width))
        })?;
        graph.output("hidden_states", &hidden)?;
        Ok(BuiltAttentionSubsampleVision {
            graph: graph.finish()?,
            image_side: self.image_side,
            tokens: side * side,
            hidden_size,
        })
    }
}
