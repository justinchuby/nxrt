//! Disentangled scores for variable-length waveform encoder frames.

use super::{AffineNorm, DTYPE, TransformerLayer, WaveformTransformerEncoder, invalid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    models::{
        absolute_seq2seq::unsqueeze,
        encoder::{position_heads, select_position_scores},
    },
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType};

pub struct DisentangledWaveformPosition {
    pub table: String,
    pub norm: Option<AffineNorm>,
    pub max_distance: usize,
    pub buckets: Option<usize>,
    pub content_to_position: bool,
    pub position_to_content: bool,
}

pub(super) struct DisentangledInputs {
    rows: i64,
    embeddings: Value,
    content_to_position: Option<Value>,
    position_to_content: Option<Value>,
}

impl WaveformTransformerEncoder {
    pub(super) fn disentangled_inputs(
        &self,
        op: &mut OpBuilder<'_>,
        frames: &Value,
        width: usize,
        spec: &DisentangledWaveformPosition,
    ) -> Result<DisentangledInputs> {
        let span = spec.buckets.unwrap_or(spec.max_distance);
        let rows = span
            .checked_mul(2)
            .and_then(|n| i64::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("disentangled table needs a positive Int64 span"))?;
        if (!spec.content_to_position && !spec.position_to_content)
            || spec
                .buckets
                .is_some_and(|b| b < 4 || !b.is_multiple_of(2) || spec.max_distance <= b / 2 + 1)
        {
            return Err(invalid(
                "disentangled attention needs a relative term and valid logarithmic bucket geometry",
            ));
        }
        let table = self.parameter(&spec.table, Some(&[rows as usize, width]))?;
        let embeddings = read_parameter(op, &table, DTYPE)?;
        let embeddings = if let Some(norm) = &spec.norm {
            self.norm(norm, width)?.forward(op, embeddings)?
        } else {
            embeddings
        };
        let tokens = Self::bounded_tokens(op, frames, self.heads)?;
        let position = op.onnx(
            "Range",
            &[Input::I64(0), (&tokens).into(), Input::I64(1)],
            &[],
        )?;
        let query = unsqueeze(op, &position, &[1])?;
        let key = unsqueeze(op, &position, &[0])?;
        let delta = op.sub(&query, &key)?;
        let bucket = if let Some(buckets) = spec.buckets {
            logarithmic_bucket(op, &delta, buckets, spec.max_distance)?
        } else {
            delta
        };
        let indices = |op: &mut OpBuilder<'_>, sign| {
            let shifted = op.onnx(sign, &[Input::I64(span as i64), (&bucket).into()], &[])?;
            op.onnx(
                "Clip",
                &[(&shifted).into(), Input::I64(0), Input::I64(rows - 1)],
                &[],
            )
        };
        let content_to_position = spec
            .content_to_position
            .then(|| indices(op, "Add"))
            .transpose()?;
        let position_to_content = spec
            .position_to_content
            .then(|| indices(op, "Sub"))
            .transpose()?;
        Ok(DisentangledInputs {
            rows,
            embeddings,
            content_to_position,
            position_to_content,
        })
    }

    pub(super) fn disentangled_attention(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &TransformerLayer,
        input: &DisentangledInputs,
        [q, k, v]: [&Value; 3],
        keys: Option<&Value>,
        width: usize,
    ) -> Result<Value> {
        let heads = self.heads;
        let head_width = width / heads;
        let split = |op: &mut OpBuilder<'_>, x: &Value| {
            let x = op.reshape_to(x, &[0, 0, heads as i64, head_width as i64])?;
            op.transpose(&x, &[0, 2, 1, 3])
        };
        let q = split(op, q)?;
        let k = split(op, k)?;
        let v = split(op, v)?;
        let terms = 1
            + usize::from(input.content_to_position.is_some())
            + usize::from(input.position_to_content.is_some());
        let scale = (head_width as f32 * terms as f32).sqrt();
        let kt = op.transpose(&k, &[0, 1, 3, 2])?;
        let kt = op.onnx("Div", &[(&kt).into(), Input::F32(scale)], &[])?;
        let content = op.matmul(&q, &kt)?;
        let target = op.shape(&content)?;
        let mut relative = None;
        for (indices, weights, rows, position_is_key) in [
            (input.content_to_position.as_ref(), &layer.key, &q, true),
            (input.position_to_content.as_ref(), &layer.query, &k, false),
        ] {
            if let Some(indices) = indices {
                let projected = self
                    .linear(weights)?
                    .forward(op, input.embeddings.clone())?;
                let position = position_heads(op, &projected, input.rows, heads, head_width)?;
                let term =
                    select_position_scores(op, rows, &position, indices, &target, position_is_key)?;
                let term = op.onnx("Div", &[(&term).into(), Input::F32(scale)], &[])?;
                relative = Some(if let Some(prev) = relative {
                    op.add(&prev, &term)?
                } else {
                    term
                });
            }
        }
        let mut scores = if let Some(relative) = relative {
            op.add(&content, &relative)?
        } else {
            content
        };
        if let Some(keys) = keys {
            scores = op.onnx(
                "Where",
                &[keys.into(), (&scores).into(), Input::F32(f32::MIN)],
                &[],
            )?;
        }
        let mut probabilities = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        if let Some(keys) = keys {
            probabilities = op.onnx(
                "Where",
                &[keys.into(), (&probabilities).into(), Input::F32(0.)],
                &[],
            )?;
        }
        let context = op.matmul(&probabilities, &v)?;
        let context = op.transpose(&context, &[0, 2, 1, 3])?;
        op.reshape_to(&context, &[0, 0, width as i64])
    }
}

fn logarithmic_bucket(
    op: &mut OpBuilder<'_>,
    delta: &Value,
    buckets: usize,
    max: usize,
) -> Result<Value> {
    let mid = (buckets / 2) as i64;
    let distance = op.unary("Abs", delta)?;
    let exact = op.onnx("LessOrEqual", &[(&distance).into(), Input::I64(mid)], &[])?;
    let nonzero = op.onnx("Max", &[(&distance).into(), Input::I64(mid)], &[])?;
    let float = op.cast(&nonzero, DTYPE)?;
    let ratio = op.onnx("Div", &[(&float).into(), Input::F32(mid as f32)], &[])?;
    let log = op.unary("Log", &ratio)?;
    let denominator = op.onnx(
        "Log",
        &[Input::F32(((max - 1) as f64 / mid as f64) as f32)],
        &[],
    )?;
    let fraction = op.div(&log, &denominator)?;
    let scaled = op.onnx(
        "Mul",
        &[(&fraction).into(), Input::F32((mid - 1) as f32)],
        &[],
    )?;
    let scaled = op.unary("Ceil", &scaled)?;
    let scaled = op.onnx("Add", &[(&scaled).into(), Input::F32(mid as f32)], &[])?;
    let bucket = op.cast(&scaled, DataType::Int64)?;
    let sign = op.unary("Sign", delta)?;
    let bucket = op.mul(&bucket, &sign)?;
    op.onnx(
        "Where",
        &[(&exact).into(), delta.into(), (&bucket).into()],
        &[],
    )
}
