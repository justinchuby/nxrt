use super::*;

/// Explicit geometry, storage and attention semantics for the shared operation.
#[derive(Clone, Copy)]
pub(crate) struct CausalAttentionOptions<'a> {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub scale: Option<f32>,
    pub softcap: Option<f32>,
    pub sinks: Option<&'a Parameter>,
    pub mask: CausalAttentionMask<'a>,
}

#[derive(Clone, Copy)]
pub(crate) enum CausalAttentionMask<'a> {
    AppendOrder {
        mask: Option<&'a Value>,
        window: Option<&'a SlidingWindowMask>,
    },
    AppendLinearBias(&'a nn::LinearDistanceBias, Option<&'a Value>),
    PositionOrder {
        keep: Option<&'a Value>,
        window: Option<&'a SlidingWindowMask>,
        mask: &'a nn::PositionCausalMask,
        positions: &'a Value,
        history: &'a Value,
    },
    PrefixWindow {
        keep: Option<&'a Value>,
        mask: &'a nn::PrefixWindowMask,
        positions: &'a Value,
        history: &'a Value,
    },
    Chunked {
        mask: &'a ChunkedAttentionMask,
        keep: Option<&'a Value>,
    },
}

// Only append-indexed rules need to ask how to obtain the key extent.
pub(super) enum MaskSource<'a> {
    Past(&'a KvCache),
    Appended(&'a KvState),
}

impl<'a> CausalAttentionMask<'a> {
    pub(super) fn lower(
        self,
        op: &mut OpBuilder<'_>,
        query: &Value,
        source: MaskSource<'_>,
    ) -> Result<(Option<Value>, Option<&'a SlidingWindowMask>, bool)> {
        Ok(match self {
            CausalAttentionMask::AppendOrder { mask, window } => (mask.cloned(), window, true),
            CausalAttentionMask::AppendLinearBias(bias, keep) => {
                let bias = match source {
                    MaskSource::Past(cache) => {
                        bias.for_appended_keys(op, query, &cache.operands()[0])?
                    }
                    MaskSource::Appended(next) => bias.for_history(op, next)?,
                };
                (
                    Some(nn::PositionMaskValue::restrict_bias(op, bias, keep)?),
                    None,
                    true,
                )
            }
            CausalAttentionMask::PositionOrder {
                keep,
                window,
                mask,
                positions,
                history,
            } => {
                let position = mask.forward(
                    op,
                    nn::PositionBiasInputs {
                        query_positions: positions.clone(),
                        key_positions: history.clone(),
                    },
                )?;
                let position = match keep {
                    Some(keep) => position.intersect(op, keep.clone())?,
                    None => position,
                };
                // Position order alone need not follow append order. The optional
                // local window also imposed append causality on the original mask.
                (Some(position.into_value()), window, window.is_some())
            }
            CausalAttentionMask::PrefixWindow {
                keep,
                mask,
                positions,
                history,
            } => {
                let local = mask.batched(
                    op,
                    nn::PositionBiasInputs {
                        query_positions: positions.clone(),
                        key_positions: history.clone(),
                    },
                )?;
                (
                    Some(nn::PositionMaskValue::restrict_visibility(op, local, keep)?),
                    None,
                    false,
                )
            }
            CausalAttentionMask::Chunked { mask, keep } => {
                let cache = match source {
                    MaskSource::Past(cache) => cache,
                    MaskSource::Appended(next) => {
                        return Ok((
                            Some(mask.same_chunk_for_history(op, query, next, keep)?),
                            None,
                            true,
                        ));
                    }
                };
                let same = mask.forward(
                    op,
                    WindowInputs {
                        query: query.clone(),
                        past_key: cache.operands()[0].clone(),
                    },
                )?;
                (
                    Some(nn::PositionMaskValue::restrict_visibility(op, same, keep)?),
                    None,
                    true,
                )
            }
        })
    }
}

/// Format-independent causal Attention and logical cache outputs.
pub(crate) fn causal_attention_with_state(
    op: &mut OpBuilder<'_>,
    query: Value,
    key: Value,
    value: Value,
    cache: &KvCache,
    options: CausalAttentionOptions<'_>,
) -> Result<(Value, KvCache)> {
    lower_causal_attention(
        op,
        query,
        key,
        value,
        cache,
        options,
        OpBuilder::kv_causal_attention,
    )
}

pub(crate) fn causal_attention_with_pending_state(
    op: &mut OpBuilder<'_>,
    query: Value,
    key: Value,
    value: Value,
    cache: &KvCache,
    options: CausalAttentionOptions<'_>,
) -> Result<(Value, crate::state::PendingCausalKv)> {
    lower_causal_attention(
        op,
        query,
        key,
        value,
        cache,
        options,
        OpBuilder::kv_causal_attention_pending,
    )
}

pub(super) type CausalKvEmitter<'a, C> = fn(
    &mut OpBuilder<'a>,
    &KvCache,
    [&Value; 3],
    Option<&Value>,
    &[(&str, Attribute)],
    bool,
    Option<&SlidingWindowMask>,
) -> Result<(Value, C, Option<Value>)>;

pub(super) fn lower_causal_attention<'a, C>(
    op: &mut OpBuilder<'a>,
    query: Value,
    key: Value,
    value: Value,
    cache: &KvCache,
    options: CausalAttentionOptions<'_>,
    emit: CausalKvEmitter<'a, C>,
) -> Result<(Value, C)> {
    let CausalAttentionOptions {
        query_heads,
        kv_heads,
        scale,
        softcap,
        sinks,
        mask,
    } = options;
    let (query, scale) = op.attention_scale(query, scale)?;
    let (mask, window, is_causal) = mask.lower(op, &query, MaskSource::Past(cache))?;
    let mut attributes = vec![
        ("is_causal", Attribute::Int(i64::from(is_causal))),
        ("q_num_heads", Attribute::Int(query_heads as i64)),
        ("kv_num_heads", Attribute::Int(kv_heads as i64)),
    ];
    if let Some(window) = window {
        attributes.push(("left_window_size", Attribute::Int(window.left_extent())));
    }
    if let Some(scale) = scale {
        attributes.push(("scale", Attribute::Float(scale)));
    }
    if let Some(cap) = softcap {
        attributes.push(("softcap", Attribute::Float(cap)));
    }
    if sinks.is_some() {
        // qk_matmul_output_mode = 2 yields post-mask, post-softcap logits [B, H_q, T_q, T_kv]
        // so attention sinks apply the exact identity:
        //   O_sink = sigmoid(logsumexp(scores, -1) - sink_h) * O_no_sink
        attributes.push(("qk_matmul_output_mode", Attribute::Int(2)));
    }
    let qkv = [&query, &key, &value];
    let (mut context, cache, scores) = emit(
        op,
        cache,
        qkv,
        mask.as_ref(),
        &attributes,
        sinks.is_some(),
        window,
    )?;
    if let Some(sinks) = sinks {
        let scores = scores.ok_or_else(|| {
            invalid(
                "attention",
                "canonical operator omitted qk scores for sinks",
            )
        })?;
        let gate = sink_gate(op, &scores, sinks, query_heads)?;
        let gate = op.transpose(&gate, &[0, 2, 1, 3])?;
        let ctx_4d = op.reshape_to(&context, &[0, 0, query_heads as i64, -1])?;
        let gated = op.mul(&ctx_4d, &gate)?;
        context = op.reshape_to(&gated, &[0, 0, -1])?;
    }

    Ok((context, cache))
}

/// A learned sink contributes to the normalizer but has zero value.
/// Share the gate between merged and head-major context layouts.
pub(super) fn sink_gate(
    op: &mut OpBuilder<'_>,
    scores: &Value,
    sinks: &Parameter,
    query_heads: usize,
) -> Result<Value> {
    let lse = op.onnx(
        "ReduceLogSumExp",
        &[Input::Value(scores), Input::Ints(&[-1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    let sink_logits = nn::read_parameter(op, sinks, DataType::Float32)?;
    let sink_logits = op.reshape_to(&sink_logits, &[1, query_heads as i64, 1, 1])?;
    let diff = op.sub(&lse, &sink_logits)?;
    op.unary("Sigmoid", &diff)
}

pub(super) fn apply_gain(op: &mut OpBuilder<'_>, value: Value, gain: f32) -> Result<Value> {
    if gain == 1. {
        Ok(value)
    } else {
        op.onnx("Mul", &[Input::Value(&value), Input::F32(gain)], &[])
    }
}

/// Borrowed execution policy for the one sequential residual/FFN envelope.
pub(crate) enum SequentialFinish<'a, N, F> {
    FeedForward {
        after_attention: Option<&'a N>,
        norm: Option<&'a N>,
        mlp: &'a F,
        post: Option<&'a N>,
    },
    PreserveInput,
}

pub(crate) fn sequential_finish<N, F>(
    op: &mut OpBuilder<'_>,
    residual: Value,
    branch: Option<Value>,
    finish: SequentialFinish<'_, N, F>,
    gain: f32,
) -> Result<Value>
where
    N: Module<Inputs = Value, Outputs = Value>,
    F: Module<Inputs = Value, Outputs = Value>,
{
    match finish {
        SequentialFinish::PreserveInput => Ok(residual),
        SequentialFinish::FeedForward {
            after_attention,
            norm,
            mlp,
            post,
        } => {
            let residual = match branch {
                Some(branch) => {
                    let branch = apply_gain(op, branch, gain)?;
                    op.add(&residual, &branch)?
                }
                None => residual,
            };
            let residual = match after_attention {
                Some(norm) => {
                    op.with_scope("attention_residual_norm", |op| norm.forward(op, residual))?
                }
                None => residual,
            };
            let unit = match norm {
                Some(norm) => op.with_scope("post_attention_layernorm", |op| {
                    norm.forward(op, residual.clone())
                })?,
                None => residual.clone(),
            };
            let branch = op.with_scope("mlp", |op| mlp.forward(op, unit))?;
            let branch = match post {
                Some(norm) => {
                    op.with_scope("post_feedforward_layernorm", |op| norm.forward(op, branch))?
                }
                None => branch,
            };
            let branch = apply_gain(op, branch, gain)?;
            op.add(&residual, &branch)
        }
    }
}
