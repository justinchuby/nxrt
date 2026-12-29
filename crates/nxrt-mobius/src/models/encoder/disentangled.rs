use super::{EncoderLayerDefinition, NonCausalEncoder, bad};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    component::LinearWeights,
    models::dense::QkvWeights,
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType};

#[derive(Clone, Debug)]
pub enum RelativeProjection {
    Shared,
    Separate(LinearWeights),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisentangledScale {
    QueriesAndPositionQueries,
    KeysAndRelativeScores,
}

#[derive(Clone, Debug)]
pub struct DisentangledPosition {
    pub table: String,
    pub norm: Option<super::NormSpec>,
    pub max_distance: usize,
    pub buckets: Option<usize>,
    pub scale: DisentangledScale,
    pub content_to_position: Option<RelativeProjection>,
    pub position_to_content: Option<RelativeProjection>,
}

fn scaled(op: &mut OpBuilder<'_>, value: &Value, scale: f32) -> Result<Value> {
    op.onnx("Mul", &[value.into(), Input::F32(scale)], &[])
}

fn bucket(delta: i64, buckets: Option<usize>, max_distance: usize) -> i64 {
    let Some(buckets) = buckets else { return delta };
    let mid = (buckets / 2) as i64;
    let distance = delta.abs();
    if distance <= mid {
        return delta;
    }
    let denominator = ((max_distance - 1) as f64 / mid as f64) as f32;
    let scaled =
        ((distance as f32 / mid as f32).ln() / denominator.ln() * (mid - 1) as f32).ceil() as i64;
    delta.signum() * (mid + scaled)
}

fn index_banks(
    op: &mut OpBuilder<'_>,
    positions: [&Value; 2],
    context: i64,
    span: i64,
    spec: &DisentangledPosition,
) -> Result<(Value, Value)> {
    let size = usize::try_from(context)
        .ok()
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_sub(1))
        .and_then(|n| n.checked_mul(2 * size_of::<i64>()))
        .ok_or_else(|| bad("relative index table extent overflows; reduce the context length"))?;
    let key = format!(
        "disentangled/{context}/{span}/{:?}/{}",
        spec.buckets, spec.max_distance
    )
    .into_bytes();
    // Both views come from one SequenceOrder, so the column identifies the pair.
    let [query, keys] = positions;
    op.memo_pair(query, key, |o| {
        o.check_inline_budget(size)?;
        let delta = o.sub(query, keys)?;
        let offset = o.onnx("Add", &[(&delta).into(), Input::I64(context - 1)], &[])?;
        let last = 2 * span - 1;
        let mut gather = |direction: i64| {
            let indices: Vec<_> = (1 - context..context)
                .map(|r| {
                    (span + direction * bucket(r, spec.buckets, spec.max_distance)).clamp(0, last)
                })
                .collect();
            o.onnx("Gather", &[Input::Ints(&indices), (&offset).into()], &[])
        };
        Ok((gather(1)?, gather(-1)?))
    })
}

impl NonCausalEncoder {
    pub(super) fn disentangled_context(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &EncoderLayerDefinition,
        spec: &DisentangledPosition,
        [q, k, v]: [&Value; 3],
        positions: [&Value; 2],
        key_mask: Option<&Value>,
    ) -> Result<Value> {
        if layer.heads != layer.kv_heads || layer.symmetric_window.is_some() {
            return Err(bad(
                "disentangled attention requires equal query/key heads and full encoder visibility",
            ));
        }
        let span = spec.buckets.unwrap_or(spec.max_distance);
        let rows = span.checked_mul(2).and_then(|n| i64::try_from(n).ok());
        let context = i64::try_from(self.def.context).ok();
        let (Some(rows), Some(context)) = (rows, context) else {
            return Err(bad(
                "disentangled relative dimensions exceed ONNX Int64; reduce the position span or context",
            ));
        };
        if rows == 0
            || context == 0
            || (spec.content_to_position.is_none() && spec.position_to_content.is_none())
            || spec
                .buckets
                .is_some_and(|b| b < 4 || !b.is_multiple_of(2) || spec.max_distance <= b / 2 + 1)
        {
            return Err(bad(
                "disentangled attention requires a positive relative span and at least one relative term; logarithmic buckets require an even count of at least four and max distance above the midpoint",
            ));
        }
        let span = rows / 2;
        let (positive, negative) = index_banks(op, positions, context, span, spec)?;

        let table = self.param(&spec.table)?;
        if table.binding().logical_shape != [rows as usize, self.def.hidden] {
            return Err(bad(format!(
                "relative table {:?} must be shaped [{rows}, {}], got {:?}; restore the original positions",
                spec.table,
                self.def.hidden,
                table.binding().logical_shape
            )));
        }
        let embeddings = read_parameter(op, &table, DataType::Float32)?;
        let embeddings = if let Some(norm) = &spec.norm {
            // Relative embeddings can share a table while using distinct affine parameters.
            let key = format!(
                "disentangled/norm/{:?}/{:?}/{:?}/{}",
                norm.kind,
                norm.weight,
                norm.bias,
                norm.epsilon.to_bits()
            );
            op.memo_value(&embeddings, key.into_bytes(), |op| {
                self.apply_norm(op, norm, embeddings.clone())
            })?
        } else {
            embeddings
        };
        let query_scaled = spec.scale == DisentangledScale::QueriesAndPositionQueries;
        let mut kt = op.transpose(k, &[0, 1, 3, 2])?;
        let queries;
        let q = if query_scaled {
            queries = scaled(op, q, layer.attention_scale)?;
            &queries
        } else {
            kt = scaled(op, &kt, layer.attention_scale)?;
            q
        };
        let mut scores = op.onnx("MatMul", &[q.into(), (&kt).into()], &[])?;
        let target = op.shape(&scores)?;
        for (projection, indices, content, position_is_key) in [
            (spec.content_to_position.as_ref(), &positive, q, true),
            (spec.position_to_content.as_ref(), &negative, k, false),
        ] {
            let Some(projection) = projection else {
                continue;
            };
            let weights = match (projection, &layer.qkv, position_is_key) {
                (RelativeProjection::Separate(weights), _, _) => weights,
                (RelativeProjection::Shared, QkvWeights::Separate { key, .. }, true) => key,
                (RelativeProjection::Shared, QkvWeights::Separate { query, .. }, false) => query,
                _ => {
                    return Err(bad(
                        "shared relative projection requires separate original query and key weights",
                    ));
                }
            };
            let projected = self.make_linear(weights)?.forward(op, embeddings.clone())?;
            let mut heads = position_heads(op, &projected, rows, layer.heads, layer.head_width)?;
            if query_scaled && !position_is_key {
                heads = scaled(op, &heads, layer.attention_scale)?;
            }
            let mut bias =
                select_position_scores(op, content, &heads, indices, &target, position_is_key)?;
            if !query_scaled {
                bias = scaled(op, &bias, layer.attention_scale)?;
            }

            scores = op.add(&scores, &bias)?;
        }
        if let Some(keys) = key_mask {
            let keep = op.memo_value(keys, b"disentangled/pair_visibility".to_vec(), |op| {
                let queries = op.transpose(keys, &[0, 1, 3, 2])?;
                op.onnx("And", &[keys.into(), (&queries).into()], &[])
            })?;
            // A fully masked query uses a uniform softmax in the source.
            scores = op.onnx(
                "Where",
                &[(&keep).into(), (&scores).into(), Input::F32(f32::MIN)],
                &[],
            )?;
        }
        let probabilities = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        op.onnx("MatMul", &[(&probabilities).into(), v.into()], &[])
    }
}

pub(crate) fn position_heads(
    op: &mut OpBuilder<'_>,
    projected: &Value,
    rows: i64,
    heads: usize,
    head_width: usize,
) -> Result<Value> {
    let heads = op.reshape_to(projected, &[rows, heads as i64, head_width as i64])?;
    let heads = op.transpose(&heads, &[1, 2, 0])?;
    op.onnx("Unsqueeze", &[(&heads).into(), Input::Ints(&[0])], &[])
}

pub(crate) fn select_position_scores(
    op: &mut OpBuilder<'_>,
    content: &Value,
    position: &Value,
    indices: &Value,
    target: &Value,
    position_is_key: bool,
) -> Result<Value> {
    let positional = op.matmul(content, position)?;
    let indices = op.onnx("Expand", &[indices.into(), target.into()], &[])?;
    let selected = op.onnx(
        "GatherElements",
        &[(&positional).into(), (&indices).into()],
        &[("axis", Attribute::Int(-1))],
    )?;
    if position_is_key {
        Ok(selected)
    } else {
        op.transpose(&selected, &[0, 1, 3, 2])
    }
}
