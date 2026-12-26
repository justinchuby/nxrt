//! Float32 bidirectional attention with learned content and relative position biases.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Linear, Projection3, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
use std::num::NonZeroUsize;

pub struct RelativeFrameAttention {
    pub heads: NonZeroUsize,
    pub width: NonZeroUsize,
    pub projections: Projection3,
    pub relative_key: Linear,
    pub output: Linear,
    pub content_bias: Parameter,
    pub position_bias: Parameter,
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axes: &[i64]) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(axes)], &[])
}

impl RelativeFrameAttention {
    fn geometry(&self) -> Result<(i64, i64, i64)> {
        let hidden = self.projections.input_width();
        let heads = self.heads.get();
        let width = self.width.get();
        let lanes = heads.checked_mul(width).and_then(|n| i64::try_from(n).ok());
        if let (Ok(hidden_i), Some(lanes)) = (i64::try_from(hidden), lanes)
            && hidden > 0
            && hidden.is_multiple_of(2)
            && self.projections.output_widths() == [lanes as usize; 3]
            && self.relative_key.input_width() == hidden
            && self.relative_key.output_width() == lanes as usize
            && self.output.input_width() == lanes as usize
            && self.output.output_width() == hidden
            && [&self.content_bias, &self.position_bias]
                .iter()
                .all(|p| p.binding().logical_shape == [heads, width])
        {
            return Ok((hidden_i, heads as i64, width as i64));
        }
        Err(MobiusError::InvalidArgument(
            "relative frame attention requires an even hidden width, matching QKV, relative-key and output widths, and one content/position bias per head lane".into(),
        ))
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (hidden, _, _) = self.geometry()?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let frames = graph.symbol("frames")?;
        let x = graph.input(
            "hidden_states",
            DataType::Float32,
            vec![batch, frames, (hidden as usize).into()],
        )?;
        let mask = graph.input("attention_mask", DataType::Bool, vec![batch, frames])?;
        let out = self.forward(&mut graph.ops(), x, &mask)?;
        graph.output("attention_output", &out)?;
        graph.finish()
    }

    pub fn forward(&self, op: &mut OpBuilder<'_>, x: Value, mask: &Value) -> Result<Value> {
        let keep = unsqueeze(op, mask, &[1, 2])?;
        self.forward_visible(op, x, &keep)
    }

    pub(super) fn forward_visible(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        keep: &Value,
    ) -> Result<Value> {
        let (hidden, heads, width) = self.geometry()?;
        let shape = op.shape(&x)?;
        let time = op.onnx("Gather", &[(&shape).into(), 1i64.into()], &[])?;
        let start = op.onnx("Sub", &[(&time).into(), 1i64.into()], &[])?;
        let limit = op.unary("Neg", &time)?;
        let position = op.onnx(
            "Range",
            &[(&start).into(), (&limit).into(), (-1i64).into()],
            &[],
        )?;
        let position = op.cast(&position, DataType::Float32)?;
        let position = unsqueeze(op, &position, &[-1])?;
        let half = hidden as usize / 2;
        let bytes = half.checked_mul(4).ok_or_else(|| {
            MobiusError::InvalidArgument(
                "relative frame position frequencies exceed addressable inline storage".into(),
            )
        })?;
        op.check_inline_budget(bytes)?;
        let freq = TensorData::from_raw(
            DataType::Float32,
            vec![half],
            (0..half)
                .flat_map(|i| (1. / 10000f32.powf(i as f32 / half as f32)).to_le_bytes())
                .collect(),
        );
        let freq = op.constant(&freq)?;
        let phase = op.mul(&position, &freq)?;
        let sin = op.unary("Sin", &phase)?;
        let cos = op.unary("Cos", &phase)?;
        let sin = unsqueeze(op, &sin, &[-1])?;
        let cos = unsqueeze(op, &cos, &[-1])?;
        let relative = op.onnx(
            "Concat",
            &[(&sin).into(), (&cos).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let relative = op.reshape_to(&relative, &[1, -1, hidden])?;
        let relative = self.relative_key.forward(op, relative)?;
        let relative = op.reshape_to(&relative, &[1, -1, heads, width])?;
        let relative = op.transpose(&relative, &[0, 2, 3, 1])?;
        let qkv = self.projections.forward(op, x)?;
        let split = |op: &mut OpBuilder<'_>, x: &Value, perm: &[i64]| {
            let x = op.reshape_to(x, &[0, 0, heads, width])?;
            op.transpose(&x, perm)
        };
        let q = split(op, &qkv.query, &[0, 2, 1, 3])?;
        let k = split(op, &qkv.key, &[0, 2, 3, 1])?;
        let v = split(op, &qkv.value, &[0, 2, 1, 3])?;
        let u = read_parameter(op, &self.content_bias, DataType::Float32)?;
        let b = read_parameter(op, &self.position_bias, DataType::Float32)?;
        let u = unsqueeze(op, &u, &[0, 2])?;
        let b = unsqueeze(op, &b, &[0, 2])?;
        let content = op.add(&q, &u)?;
        let position = op.add(&q, &b)?;
        let content = op.matmul(&content, &k)?;
        let position = op.matmul(&position, &relative)?;
        // The source's padded relative shift maps (query, key) to T-1-query+key.
        let rows = op.onnx("Range", &[0i64.into(), (&time).into(), 1i64.into()], &[])?;
        let query = unsqueeze(op, &rows, &[1])?;
        let offset = op.sub(&start, &query)?;
        let index = op.add(&offset, &rows)?;
        let index = unsqueeze(op, &index, &[0, 1])?;
        let target = op.shape(&content)?;
        let index = op.onnx("Expand", &[(&index).into(), (&target).into()], &[])?;
        let position = op.onnx(
            "GatherElements",
            &[(&position).into(), (&index).into()],
            &[("axis", Attribute::Int(3))],
        )?;
        let scale = (width as f64).sqrt().recip() as f32;
        let content = op.onnx("Mul", &[(&content).into(), scale.into()], &[])?;
        let position = op.onnx("Mul", &[(&position).into(), scale.into()], &[])?;
        let position = op.onnx(
            "Where",
            &[keep.into(), (&position).into(), Input::F32(f32::MIN)],
            &[],
        )?;
        let scores = op.add(&content, &position)?;
        let probs = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let x = op.matmul(&probs, &v)?;
        let x = op.transpose(&x, &[0, 2, 1, 3])?;
        let x = op.reshape_to(&x, &[0, 0, heads * width])?;
        self.output.forward(op, x)
    }
}
