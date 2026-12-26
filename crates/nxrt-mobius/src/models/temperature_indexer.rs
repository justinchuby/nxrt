//! Sparse token selection with position-dependent query temperature.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{LayerNorm, Linear, TiledFp8Weight, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct TemperatureIndexer {
    pub hidden: NonZeroUsize,
    pub heads: NonZeroUsize,
    pub head_width: NonZeroUsize,
    pub budget: NonZeroUsize,
    pub rotary_prefix: Option<NonZeroUsize>,
    pub dtype: DataType,
    pub query_norm: LayerNorm,
    pub key_norm: LayerNorm,
    pub query: TiledFp8Weight,
    pub key: Linear,
    pub head_weights: Linear,
    pub temperature_scale: Parameter,
    pub temperature_bias: Parameter,
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axis: i64) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(&[axis])], &[])
}

fn rotate(op: &mut OpBuilder<'_>, x: &Value, cos: &Value, sin: &Value, n: i64) -> Result<Value> {
    let mut split = |start, end, step| {
        op.onnx(
            "Slice",
            &[
                x.into(),
                Input::Ints(&[start]),
                Input::Ints(&[end]),
                Input::Ints(&[-1]),
                Input::Ints(&[step]),
            ],
            &[],
        )
    };
    let even = split(0, n, 2)?;
    let odd = split(1, n, 2)?;
    let tail = split(n, i64::MAX, 1)?;
    let ec = op.mul(&even, cos)?;
    let os = op.mul(&odd, sin)?;
    let oc = op.mul(&odd, cos)?;
    let es = op.mul(&even, sin)?;
    let first = op.sub(&ec, &os)?;
    let second = op.add(&oc, &es)?;
    op.onnx(
        "Concat",
        &[(&first).into(), (&second).into(), (&tail).into()],
        &[("axis", Attribute::Int(-1))],
    )
}

impl TemperatureIndexer {
    /// Select physical indices for current keys. The caller owns visibility;
    /// this graph neither compacts tokens nor maintains a cache.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let dim = |n: NonZeroUsize| {
            i64::try_from(n.get()).map_err(|_| {
                MobiusError::InvalidArgument("temperature indexer dimensions must fit Int64".into())
            })
        };
        let (heads, width, budget) = (dim(self.heads)?, dim(self.head_width)?, dim(self.budget)?);
        let hidden = self.hidden.get();
        let hidden_i64 = dim(self.hidden)?;
        let rotary = self.rotary_prefix.map(dim).transpose()?;
        if rotary.is_some_and(|r| r > width || r % 2 != 0)
            || heads
                .checked_mul(width)
                .is_none_or(|q| self.query.shape() != [q, hidden_i64])
            || self.key.input_width() != hidden
            || self.key.output_width() != self.head_width.get()
            || self.head_weights.input_width() != hidden
            || self.head_weights.output_width() != self.heads.get()
            || [&self.temperature_scale, &self.temperature_bias]
                .iter()
                .any(|p| p.binding().logical_shape != [self.heads.get()])
        {
            return Err(MobiusError::InvalidArgument(
                "temperature indexer requires matching hidden/head projection widths, a temperature pair per head, and an even in-range rotary prefix".into(),
            ));
        }
        let dtype = self.dtype;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let tokens = graph.symbol("tokens")?;
        let x = graph.input("hidden_states", dtype, vec![batch, tokens, hidden.into()])?;
        let positions = graph.input("position_ids", DataType::Int64, vec![batch, tokens])?;
        let visibility = graph.input("visibility", DataType::Bool, vec![batch, tokens, tokens])?;
        let factors = rotary
            .map(|n| -> Result<_> {
                let shape = vec![batch, tokens, (n as usize / 2).into()];
                Ok((
                    n,
                    graph.input("rotary_cos", dtype, shape.clone())?,
                    graph.input("rotary_sin", dtype, shape)?,
                ))
            })
            .transpose()?;
        let op = &mut graph.ops();
        let q = self.query_norm.forward(op, x.clone())?;
        let q = self.query.project_dynamic(op, &q)?;
        let q = op.reshape_to(&q, &[0, -1, heads, width])?;
        let positions = op.onnx("Add", &[(&positions).into(), 1i64.into()], &[])?;
        let positions = op.cast(&positions, DataType::Float32)?;
        let log = op.unary("Log", &positions)?;
        let log = op.cast(&log, dtype)?;
        let log = unsqueeze(op, &log, -1)?;
        let scale = read_parameter(op, &self.temperature_scale, dtype)?;
        let bias = read_parameter(op, &self.temperature_bias, dtype)?;
        let temperature = op.mul(&log, &scale)?;
        let temperature = op.add(&temperature, &bias)?;
        let temperature = unsqueeze(op, &temperature, -1)?;
        let q = op.mul(&q, &temperature)?;
        let wide_x = op.cast(&x, DataType::Float32)?;
        let k = self.key.forward(op, wide_x.clone())?;
        let k = op.cast(&k, dtype)?;
        let k = self.key_norm.forward(op, k)?;
        let (q, k) = if let Some((n, cos, sin)) = factors {
            let cos = unsqueeze(op, &cos, 2)?;
            let sin = unsqueeze(op, &sin, 2)?;
            let q = rotate(op, &q, &cos, &sin, n)?;
            let k = unsqueeze(op, &k, 2)?;
            let k = rotate(op, &k, &cos, &sin, n)?;
            let k = op.onnx("Squeeze", &[(&k).into(), Input::Ints(&[2])], &[])?;
            (q, k)
        } else {
            (q, k)
        };
        let q = op.cast(&q, DataType::Float32)?;
        let k = op.cast(&k, DataType::Float32)?;
        let k = op.transpose(&k, &[0, 2, 1])?;
        let k = unsqueeze(op, &k, 1)?;
        let scores = op.matmul(&q, &k)?;
        let scores = op.onnx(
            "Mul",
            &[
                (&scores).into(),
                Input::F32((width as f64).sqrt().recip() as f32),
            ],
            &[],
        )?;
        let scores = op.unary("Relu", &scores)?;
        let weights = self.head_weights.forward(op, wide_x)?;
        let weights = op.cast(&weights, dtype)?;
        let weights = op.cast(&weights, DataType::Float32)?;
        let weights = op.onnx(
            "Mul",
            &[
                (&weights).into(),
                Input::F32((heads as f64).sqrt().recip() as f32),
            ],
            &[],
        )?;
        let weights = unsqueeze(op, &weights, -2)?;
        let scores = op.matmul(&weights, &scores)?;
        let scores = op.onnx("Squeeze", &[(&scores).into(), Input::Ints(&[-2])], &[])?;
        let scores = op.onnx(
            "Where",
            &[
                (&visibility).into(),
                (&scores).into(),
                Input::F32(f32::NEG_INFINITY),
            ],
            &[],
        )?;
        let size = op.onnx(
            "Shape",
            &[(&scores).into()],
            &[("start", Attribute::Int(2))],
        )?;
        let selected = op.onnx("Min", &[(&size).into(), Input::Ints(&[budget])], &[])?;
        let [values, ids]: [Value; 2] = op
            .onnx_multi("TopK", 2, &[(&scores).into(), (&selected).into()], &[])?
            .try_into()
            .map_err(|_| {
                MobiusError::InvalidArgument(
                    "temperature indexer TopK requires scores and indices".into(),
                )
            })?;
        let masked = op.onnx(
            "Equal",
            &[(&values).into(), Input::F32(f32::NEG_INFINITY)],
            &[],
        )?;
        let ids = op.onnx(
            "Where",
            &[(&masked).into(), (-1i64).into(), (&ids).into()],
            &[],
        )?;
        let padding = op.onnx("Sub", &[Input::Ints(&[budget]), (&selected).into()], &[])?;
        let pads = op.onnx(
            "Concat",
            &[Input::Ints(&[0, 0, 0, 0, 0]), (&padding).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let ids = op.onnx("Pad", &[(&ids).into(), (&pads).into(), (-1i64).into()], &[])?;
        let ids = op.cast(&ids, DataType::Int32)?;
        graph.output("topk_indices", &ids)?;
        graph.finish()
    }
}
