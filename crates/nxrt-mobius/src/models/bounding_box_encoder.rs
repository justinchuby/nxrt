//! Bidirectional document features with learned token, sequence and box embeddings.
use std::num::NonZeroUsize;

use nxrt_ir::{Attribute, DataType, Graph};

use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{LayerNorm, Linear, Mlp, read_parameter_rows},
};

fn invalid(detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("bounding-box encoder: {detail}"))
}

pub struct BoundingBoxEmbeddings {
    pub words: Parameter,
    pub positions: Parameter,
    pub x: Parameter,
    pub y: Parameter,
    pub height: Parameter,
    pub width: Parameter,
    pub token_types: Parameter,
    pub norm: LayerNorm,
}

impl BoundingBoxEmbeddings {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ids: &Value,
        boxes: &Value,
        positions: &Value,
        types: &Value,
    ) -> Result<Value> {
        let mut coordinate = |axis| gather(op, boxes, axis, 2);
        let left = coordinate(0)?;
        let upper = coordinate(1)?;
        let right = coordinate(2)?;
        let lower = coordinate(3)?;
        let height = op.sub(&lower, &upper)?;
        let width = op.sub(&right, &left)?;

        let mut sum = lookup(op, &self.words, ids)?;
        for (table, index) in [
            (&self.positions, positions),
            (&self.x, &left),
            (&self.y, &upper),
            (&self.x, &right),
            (&self.y, &lower),
            (&self.height, &height),
            (&self.width, &width),
            (&self.token_types, types),
        ] {
            let rows = lookup(op, table, index)?;
            sum = op.add(&sum, &rows)?;
        }
        self.norm.forward(op, sum)
    }
}

fn gather(op: &mut OpBuilder<'_>, data: &Value, index: i64, axis: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[data.into(), Input::I64(index)],
        &[("axis", Attribute::Int(axis))],
    )
}

fn lookup(op: &mut OpBuilder<'_>, table: &Parameter, indices: &Value) -> Result<Value> {
    let rows = match table.binding().logical_shape.as_slice() {
        [rows, width] if *rows > 0 && *width > 0 => i64::try_from(*rows).ok(),
        _ => None,
    }
    .ok_or_else(|| {
        invalid(format!(
            "expected a positive rank-two embedding table with Int64 row count for {:?}, got {:?}; check its binding",
            table.binding().name,
            table.binding().logical_shape
        ))
    })?;
    // Unlike nonnegative embedding IDs, ONNX Gather accepts negative indices.
    // An invalid coordinate or reversed box must fail rather than wrap around.
    let negative = op.onnx("Less", &[indices.into(), Input::I64(0)], &[])?;
    let checked = op.onnx(
        "Where",
        &[(&negative).into(), Input::I64(rows), indices.into()],
        &[],
    )?;
    read_parameter_rows(op, table, &checked, DataType::Float32)
}

pub struct PostNormDocumentBlock {
    pub heads: NonZeroUsize,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub attention_out: Linear,
    pub attention_norm: LayerNorm,
    pub mlp: Mlp,
    pub output_norm: LayerNorm,
}

impl PostNormDocumentBlock {
    fn forward(&self, op: &mut OpBuilder<'_>, input: Value, mask: &Value) -> Result<Value> {
        let width = self.query.output_width();
        let heads = self.heads.get();
        if !width.is_multiple_of(heads)
            || self.key.output_width() != width
            || self.value.output_width() != width
        {
            return Err(invalid(format!(
                "Q/K/V outputs must have equal width divisible by {heads} heads; got {width}/{}/{}",
                self.key.output_width(),
                self.value.output_width()
            )));
        }
        let hid = i64::try_from(width).map_err(|_| invalid("attention width exceeds Int64"))?;
        let head_count = i64::try_from(heads).map_err(|_| invalid("head count exceeds Int64"))?;
        let split = [0, 0, head_count, hid / head_count];
        let mut project = |linear: &Linear, axes: &[i64]| {
            let projection = linear.forward(op, input.clone())?;
            let projection = op.reshape_to(&projection, &split)?;
            op.transpose(&projection, axes)
        };
        let query = project(&self.query, &[0, 2, 1, 3])?;
        let key = project(&self.key, &[0, 2, 3, 1])?;
        let value = project(&self.value, &[0, 2, 1, 3])?;
        let scores = op.matmul(&query, &key)?;
        let scale = ((width / heads) as f64).sqrt().recip() as f32;
        let scores = op.onnx("Mul", &[(&scores).into(), Input::F32(scale)], &[])?;
        let scores = op.add(&scores, mask)?;
        let probs = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let context = op.matmul(&probs, &value)?;
        let context = op.transpose(&context, &[0, 2, 1, 3])?;
        let context = op.reshape_to(&context, &[0, 0, hid])?;
        let attention = self.attention_out.forward(op, context)?;
        let residual = op.add(&input, &attention)?;
        let hidden = self.attention_norm.forward(op, residual)?;
        let feedforward = self.mlp.forward(op, hidden.clone())?;
        let residual = op.add(&hidden, &feedforward)?;
        self.output_norm.forward(op, residual)
    }
}

pub struct BoundingBoxEncoder {
    pub embeddings: BoundingBoxEmbeddings,
    pub layers: Vec<PostNormDocumentBlock>,
    pub pooler: Linear,
}

impl BoundingBoxEncoder {
    /// Builds both per-token hidden states and a first-token dense/tanh pooler.
    /// All five inputs share a positive batch and sequence extent; boxes are
    /// nonnegative, ordered `[left, upper, right, lower]` table coordinates.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let seq = graph.symbol("sequence")?;
        let tokens = vec![batch, seq];
        let ids = graph.input("input_ids", DataType::Int64, tokens.clone())?;
        let boxes = graph.input("bbox", DataType::Int64, vec![batch, seq, 4usize.into()])?;
        let mask = graph.input("attention_mask", DataType::Float32, tokens.clone())?;
        let types = graph.input("token_type_ids", DataType::Int64, tokens.clone())?;
        let positions = graph.input("position_ids", DataType::Int64, tokens)?;
        let mut hidden = graph.ops().with_scope("embeddings", |op| {
            self.embeddings
                .forward(op, &ids, &boxes, &positions, &types)
        })?;
        // A finite floor preserves the source's softmax even for all-masked
        // batches; a boolean mask or -inf would change that case.
        let mask = {
            let mut op = graph.ops();
            let mask = op.onnx("Sub", &[Input::F32(1.), (&mask).into()], &[])?;
            let mask = op.onnx("Mul", &[(&mask).into(), Input::F32(f32::MIN)], &[])?;
            op.onnx("Unsqueeze", &[(&mask).into(), Input::Ints(&[1, 2])], &[])?
        };
        for (index, layer) in self.layers.iter().enumerate() {
            hidden = graph.ops().with_scope(format!("blocks/{index}"), |op| {
                layer.forward(op, hidden, &mask)
            })?;
        }
        let pooled = graph.ops().with_scope("pooler", |op| {
            let first = gather(op, &hidden, 0, 1)?;
            let projected = self.pooler.forward(op, first)?;
            op.unary("Tanh", &projected)
        })?;
        graph.output("last_hidden_state", &hidden)?;
        graph.output("pooler_output", &pooled)?;
        graph.finish()
    }
}
