use super::*;

#[derive(Clone)]
pub(super) struct CausalBlock {
    pub(super) qkv_clip: Option<f32>,
    pub(super) qkv_clip_after_qk_norm: bool,
    pub(super) mask: ResolvedCausalMask,
    pub(super) attention_norm: Option<NormalizationModule>,
    pub(super) attention_sub_norm: Option<NormalizationModule>,
    pub(super) attention_post_norm: Option<NormalizationModule>,
    pub(super) attention_softcap: Option<f32>,
    pub(super) qkv: Projection3,
    pub(super) output: Linear,
    pub(super) query_key_normalizer: Option<QueryKeyNormalizer>,
    pub(super) post_rotary_qk_normalizer: Option<QueryKeyNormalizer>,
    pub(super) rotary: Option<RotarySpec>,
    pub(super) temp_tuning: Option<AttentionTempTuning>,
    pub(super) post_rotary_qk_norm_epsilon: Option<f32>,
    pub(super) sinks: Option<Parameter>,
    pub(super) attn_gate: Option<Linear>,
    pub(super) query_heads: usize,
    pub(super) kv_heads: usize,
    pub(super) width: usize,
    pub(super) value_width: usize,
    pub(super) attention_scale: Option<f32>,
    pub(super) attention_value_scale: Option<f32>,
}

// Both representations share projections, rotary math, gating and the complete
// residual stack. Only this boundary can inspect a tensor pair or append a
// typed history. A block returns the same representation it consumed.
pub(super) trait LayerHistory: Sized {
    fn attend(
        &self,
        layer: &CausalBlock,
        op: &mut OpBuilder<'_>,
        qkv: [Value; 3],
        input: &BlockInputs<Self>,
    ) -> Result<(Value, Self)>;
}

impl LayerHistory for KvCache {
    fn attend(
        &self,
        layer: &CausalBlock,
        op: &mut OpBuilder<'_>,
        [query, key, value]: [Value; 3],
        input: &BlockInputs<Self>,
    ) -> Result<(Value, Self)> {
        if let Some(positions) = input.fixed.as_ref() {
            let ResolvedCausalMask::AppendOrder { window } = &layer.mask else {
                return Err(invalid(
                    "fixed KV",
                    "use append-order visibility for contiguous writes",
                ));
            };
            super::super::fixed_attention::CausalReader {
                heads: layer.query_heads,
                kv_heads: layer.kv_heads,
                head_width: layer.width,
                value_width: layer.value_width,
                left: window.as_ref().map(SlidingWindowMask::left_extent),
                scale: layer.attention_scale,
                softcap: layer.attention_softcap,
            }
            .forward_state(
                op,
                crate::nn::ProjectionValues { query, key, value },
                positions,
                self,
                input.attention_mask.as_ref(),
            )
        } else {
            causal_attention_with_state(
                op,
                query,
                key,
                value,
                self,
                CausalAttentionOptions {
                    query_heads: layer.query_heads,
                    kv_heads: layer.kv_heads,
                    scale: layer.attention_scale,
                    softcap: layer.attention_softcap,
                    sinks: layer.sinks.as_ref(),
                    mask: layer.mask.bind(input)?,
                },
            )
        }
    }
}

impl LayerHistory for KvState {
    fn attend(
        &self,
        layer: &CausalBlock,
        op: &mut OpBuilder<'_>,
        [query, key, value]: [Value; 3],
        input: &BlockInputs<Self>,
    ) -> Result<(Value, Self)> {
        let extent = |n| {
            i64::try_from(n).map_err(|_| invalid("head geometry", "reshape extents must fit INT64"))
        };
        let (query, scale) = op.attention_scale(query, layer.attention_scale)?;
        let mut split = |x: &Value, heads, width| {
            let x = op.reshape_to(x, &[0, 0, extent(heads)?, extent(width)?])?;
            op.transpose(&x, &[0, 2, 1, 3])
        };
        let q = split(&query, layer.query_heads, layer.width)?;
        let k = split(&key, layer.kv_heads, layer.width)?;
        let v = split(&value, layer.kv_heads, layer.value_width)?;
        let next = self.append(op, &k, &v)?;
        let (score, window, causal) =
            layer
                .mask
                .bind(input)?
                .lower(op, &q, MaskSource::Appended(&next))?;
        let options = nxrt_ir::state::KvAttentionOptions {
            visibility: nxrt_ir::state::KvVisibility {
                causal,
                left: window.map(SlidingWindowMask::left_extent),
                right: None,
            },
            scale,
            softcap: layer.attention_softcap,
        };
        let mask = score.as_ref();
        let read = if let Some(sinks) = &layer.sinks {
            let [context, scores] = next.attention_with_scores(
                op,
                &q,
                options,
                mask,
                nxrt_ir::state::KvScoreMode::Masked,
            )?;
            let gate = sink_gate(op, &scores, sinks, layer.query_heads)?;
            op.mul(&context, &gate)?
        } else {
            next.attention_with_options(op, &q, options, mask)?
        };
        let read = op.transpose(&read, &[0, 2, 1, 3])?;
        let width = layer
            .query_heads
            .checked_mul(layer.value_width)
            .ok_or_else(|| invalid("head geometry", "merged attention width overflows usize"))?;
        Ok((op.reshape_to(&read, &[0, 0, extent(width)?])?, next))
    }
}

impl CausalBlock {
    pub(super) fn forward<C: LayerHistory>(
        &self,
        op: &mut OpBuilder<'_>,
        input: BlockInputs<C>,
        rotary: Option<&Rotary>,
        need_branch: bool,
    ) -> Result<(Option<Value>, Value, C)> {
        let normalized = match &self.attention_norm {
            Some(norm) => op.with_scope("input_layernorm", |op| {
                norm.forward(op, input.hidden.clone())
            })?,
            None => input.hidden.clone(),
        };
        let (projected, cache) = op.with_scope("self_attn", |op| {
            let projected =
                op.with_scope("qkv_proj", |op| self.qkv.forward(op, normalized.clone()))?;
            let (mut query, mut key, mut value) = (projected.query, projected.key, projected.value);
            let clip =
                |op: &mut OpBuilder<'_>, limit: f32, values: [&mut Value; 3]| -> Result<()> {
                    for tensor in values {
                        *tensor = op.onnx(
                            "Clip",
                            &[Input::Value(tensor), Input::F32(-limit), Input::F32(limit)],
                            &[],
                        )?;
                    }
                    Ok(())
                };
            if let Some(limit) = self.qkv_clip.filter(|_| !self.qkv_clip_after_qk_norm) {
                clip(op, limit, [&mut query, &mut key, &mut value])?;
            }
            if let Some(norm) = &self.query_key_normalizer {
                (query, key) = op.with_scope("qk_norm", |op| {
                    norm.forward(op, query, key, self.query_heads, self.kv_heads, self.width)
                })?;
            }
            if let Some(limit) = self.qkv_clip.filter(|_| self.qkv_clip_after_qk_norm) {
                clip(op, limit, [&mut query, &mut key, &mut value])?;
            }
            if let Some(rotary) = rotary {
                (query, key) = op.with_scope("rotary_emb", |op| {
                    rotary.rotate_pair(
                        op,
                        &input.positions,
                        (&query, self.query_heads),
                        (&key, self.kv_heads),
                    )
                })?;
            }
            if let Some(norm) = &self.post_rotary_qk_normalizer {
                (query, key) = op.with_scope("post_rotary_qk_norm", |op| {
                    norm.forward(op, query, key, self.query_heads, self.kv_heads, self.width)
                })?;
            }
            if let Some(eps) = self.post_rotary_qk_norm_epsilon {
                (query, key) = op.with_scope("post_rotary_qk_norm", |op| {
                    let rms_per_head =
                        |op: &mut OpBuilder<'_>, val: Value, heads: usize| -> Result<Value> {
                            let reshaped =
                                op.reshape_to(&val, &[0, 0, heads as i64, self.width as i64])?;
                            let normed = nn::unit_rms_norm(op, &reshaped, eps)?;
                            op.reshape_to(&normed, &[0, 0, -1])
                        };
                    let q = rms_per_head(op, query, self.query_heads)?;
                    let k = rms_per_head(op, key, self.kv_heads)?;
                    Ok((q, k))
                })?;
            }
            if let Some(tuning) = self.temp_tuning {
                query = op.with_scope("temp_tuning", |op| {
                    // Llama 4 temperature tuning:
                    //   scale(pos) = log(floor((pos + 1) / floor_scale) + 1) * attn_scale + 1
                    let mut key = b"llama4.temperature".to_vec();
                    key.extend_from_slice(&tuning.floor_scale.to_bits().to_le_bytes());
                    key.extend_from_slice(&tuning.scale.to_bits().to_le_bytes());
                    let factor = op.memo_value(&input.positions, key, |op| {
                        let pos_f32 = op.float_positions(&input.positions)?;
                        let pos_p1 =
                            op.onnx("Add", &[Input::Value(&pos_f32), Input::F32(1.)], &[])?;
                        let bucket = op.onnx(
                            "Div",
                            &[Input::Value(&pos_p1), Input::F32(tuning.floor_scale)],
                            &[],
                        )?;
                        let bucket = op.unary("Floor", &bucket)?;
                        let log_term = op.unary("Log1p", &bucket)?;
                        let scaled = op.onnx(
                            "Mul",
                            &[Input::Value(&log_term), Input::F32(tuning.scale)],
                            &[],
                        )?;
                        let factor =
                            op.onnx("Add", &[Input::Value(&scaled), Input::F32(1.)], &[])?;
                        let factor = op.onnx(
                            "Unsqueeze",
                            &[Input::Value(&factor), Input::Ints(&[-1])],
                            &[],
                        )?;
                        Ok(factor)
                    })?;
                    op.mul(&query, &factor)
                })?;
            }
            let cache = input.cache.as_ref().ok_or_else(|| {
                invalid(
                    "cache participant",
                    "causal stage requires its ordered history",
                )
            })?;
            let (mut context, cache) = cache.attend(self, op, [query, key, value], &input)?;
            let projected = if need_branch {
                if let Some(attn_gate) = &self.attn_gate {
                    let gate = op.with_scope("attn_gate", |op| {
                        let g = attn_gate.forward(op, normalized.clone())?;
                        op.unary("Sigmoid", &g)
                    })?;
                    if attn_gate.output_width() == self.query_heads && self.value_width > 1 {
                        let ctx_4d = op.reshape_to(
                            &context,
                            &[0, 0, self.query_heads as i64, self.value_width as i64],
                        )?;
                        let gate_4d = op.reshape_to(&gate, &[0, 0, self.query_heads as i64, 1])?;
                        let gated = op.mul(&ctx_4d, &gate_4d)?;
                        context = op.reshape_to(&gated, &[0, 0, -1])?;
                    } else {
                        context = op.mul(&context, &gate)?;
                    }
                }
                if let Some(sub_norm) = &self.attention_sub_norm {
                    context = op.with_scope("attn_sub_norm", |op| sub_norm.forward(op, context))?;
                }
                let mut projected =
                    op.with_scope("o_proj", |op| self.output.forward(op, context))?;
                if let Some(norm) = &self.attention_post_norm {
                    projected = op.with_scope("post_norm", |op| norm.forward(op, projected))?;
                }
                if let Some(v_scale) = self.attention_value_scale
                    && v_scale != 1.0
                {
                    projected =
                        op.onnx("Mul", &[Input::Value(&projected), Input::F32(v_scale)], &[])?;
                }
                Some(projected)
            } else {
                None
            };
            Ok((projected, cache))
        })?;

        Ok((projected, normalized, cache))
    }
}

#[derive(Clone)]
pub(super) enum AttentionModule {
    Causal(Box<CausalBlock>),
    Projection {
        norm: Option<NormalizationModule>,
        projection: Linear,
        post_norm: Option<NormalizationModule>,
    },
    Absent,
}

/// Declare local-window caches as sliding-attention state so runtimes can bind
/// storage by attention role. Ports, their order and the graph are unchanged;
/// the groups roll back, snapshot and fork together.
pub(super) fn declare_sliding_groups(
    decoder: &mut nxrt_metadata::DecoderAbi,
    module: &DenseDecoder,
) {
    let window = |layer: Option<usize>| match layer.and_then(|i| module.blocks.get(i)) {
        Some(DenseBlock {
            attention: AttentionModule::Causal(block),
            ..
        }) => match &block.mask {
            ResolvedCausalMask::AppendOrder {
                window: Some(window),
            } => std::num::NonZeroUsize::new(window.width()),
            _ => None,
        },
        _ => None,
    };
    let [group] = decoder.state_groups.as_slice() else {
        return;
    };
    if group.kind != nxrt_metadata::StateKind::FullAttention
        || !group.ports.iter().any(|port| window(port.layer).is_some())
    {
        return;
    }
    let mut base = decoder.state_groups.pop().expect("one state group");
    let ports = std::mem::take(&mut base.ports);
    let mut groups = std::collections::BTreeMap::new();
    for port in ports {
        let width = window(port.layer);
        groups
            .entry(width)
            .or_insert_with(|| {
                let mut group = base.clone();
                if let Some(window_size) = width {
                    group.name = format!("{}.sliding_{window_size}", base.name);
                    group.kind = nxrt_metadata::StateKind::SlidingAttention;
                    group.retention = Some(nxrt_metadata::WindowRetention {
                        window_size,
                        sink_tokens: 0,
                    });
                }
                group
            })
            .ports
            .push(port);
    }
    let names: std::collections::BTreeSet<_> = groups.values().map(|g| g.name.clone()).collect();
    decoder.state_groups = groups
        .into_values()
        .map(|mut group| {
            group.recovery.coordinate_with = names
                .iter()
                .filter(|n| **n != group.name)
                .cloned()
                .collect();
            group
        })
        .collect();
}

#[derive(Clone)]
#[allow(
    clippy::large_enum_variant,
    reason = "Layer assembly normally uses the feed-forward variant. Keep its modules inline."
)]
pub(super) enum FinishModule {
    FeedForward {
        norm: Option<NormalizationModule>,
        post_norm: Option<NormalizationModule>,
        mlp: FeedForwardModule,
    },
    PreserveInput,
}

impl FinishModule {
    pub(super) fn borrowed<'a>(
        &'a self,
        after_attention: Option<&'a NormalizationModule>,
    ) -> SequentialFinish<'a, NormalizationModule, FeedForwardModule> {
        match self {
            Self::FeedForward {
                norm,
                post_norm,
                mlp,
            } => SequentialFinish::FeedForward {
                after_attention,
                norm: norm.as_ref(),
                post: post_norm.as_ref(),
                mlp,
            },
            Self::PreserveInput => SequentialFinish::PreserveInput,
        }
    }
}

#[derive(Clone)]
pub(super) struct DenseBlock {
    pub(super) residual_gain: f32,
    pub(super) residual: ResidualKind,
    pub(super) attention: AttentionModule,
    pub(super) finish: FinishModule,
    pub(super) loop_post_norm: Option<NormalizationModule>,
    pub(super) attention_residual_norm: Option<NormalizationModule>,
    pub(super) router_from_block_input: bool,
}

impl DenseBlock {
    pub(super) fn forward<C: LayerHistory>(
        &self,
        op: &mut OpBuilder<'_>,
        input: BlockInputs<C>,
        rotary: Option<&Rotary>,
    ) -> Result<BlockOutputs<C>> {
        let original = input.hidden.clone();
        let need_branch = matches!(self.finish, FinishModule::FeedForward { .. });
        let (branch, normalized, cache) = match &self.attention {
            AttentionModule::Causal(causal) => {
                let (branch, normalized, cache) = causal.forward(op, input, rotary, need_branch)?;
                (branch, Some(normalized), Some(cache))
            }
            AttentionModule::Projection {
                norm,
                projection,
                post_norm,
            } => {
                if need_branch {
                    let normalized = match norm {
                        Some(norm) => norm.forward(op, input.hidden)?,
                        None => input.hidden,
                    };
                    let projected = projection.forward(op, normalized.clone())?;
                    let projected = match post_norm {
                        Some(norm) => norm.forward(op, projected)?,
                        None => projected,
                    };
                    (Some(projected), Some(normalized), None)
                } else {
                    (None, None, None)
                }
            }
            AttentionModule::Absent => (None, None, None),
        };
        let hidden = match self.residual {
            ResidualKind::Sequential => {
                if self.router_from_block_input
                    && let FinishModule::FeedForward {
                        norm,
                        post_norm,
                        mlp: FeedForwardModule::Routed(routed),
                    } = &self.finish
                {
                    let residual = match branch {
                        Some(branch) => {
                            let branch = apply_gain(op, branch, self.residual_gain)?;
                            op.add(&original, &branch)?
                        }
                        None => original.clone(),
                    };
                    let unit = match norm {
                        Some(norm) => op.with_scope("post_attention_layernorm", |op| {
                            norm.forward(op, residual.clone())
                        })?,
                        None => residual.clone(),
                    };
                    let ffn_branch = op.with_scope("mlp", |op| {
                        routed.forward_with_router_input(op, unit, original)
                    })?;
                    let ffn_branch = match post_norm {
                        Some(norm) => op.with_scope("post_feedforward_layernorm", |op| {
                            norm.forward(op, ffn_branch)
                        })?,
                        None => ffn_branch,
                    };
                    let ffn_branch = apply_gain(op, ffn_branch, self.residual_gain)?;
                    op.add(&residual, &ffn_branch)?
                } else {
                    sequential_finish(
                        op,
                        original,
                        branch,
                        self.finish.borrowed(self.attention_residual_norm.as_ref()),
                        self.residual_gain,
                    )?
                }
            }
            ResidualKind::ParallelSharedNorm | ResidualKind::ParallelDualNorm => {
                let FinishModule::FeedForward {
                    norm,
                    post_norm,
                    mlp,
                } = &self.finish
                else {
                    return Err(invalid(
                        "parallel finish",
                        "validated parallel block lost its actual FFN",
                    ));
                };
                let ffn_input = match self.residual {
                    ResidualKind::ParallelSharedNorm => normalized.ok_or_else(|| {
                        invalid(
                            "parallel source",
                            "validated shared attention normalization is absent",
                        )
                    })?,
                    ResidualKind::ParallelDualNorm => norm
                        .as_ref()
                        .ok_or_else(|| {
                            invalid(
                                "parallel source",
                                "validated independent FFN normalization is absent",
                            )
                        })?
                        .forward(op, original.clone())?,
                    ResidualKind::Sequential => {
                        return Err(invalid(
                            "parallel source",
                            "sequential block entered a parallel envelope",
                        ));
                    }
                };
                let ffn = mlp.forward(op, ffn_input)?;
                let ffn = match post_norm {
                    Some(norm) => norm.forward(op, ffn)?,
                    None => ffn,
                };
                let branch = branch.ok_or_else(|| {
                    invalid(
                        "parallel source",
                        "validated causal output branch is absent",
                    )
                })?;
                let branches = op.add(&branch, &ffn)?;
                op.add(&original, &branches)?
            }
        };
        let hidden = if let Some(loop_norm) = &self.loop_post_norm {
            op.with_scope("loop_norm", |op| loop_norm.forward(op, hidden))?
        } else {
            hidden
        };
        Ok(BlockOutputs { hidden, cache })
    }
}
