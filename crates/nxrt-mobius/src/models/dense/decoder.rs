use super::*;

/// Mathematical decoder over raw embedding values. Token lookup, public names
/// and representation selection belong to CausalLMTask.
#[derive(Clone)]
pub struct DenseDecoder {
    pub(super) logits_gain: f32,
    pub input_embedding: Parameter,
    pub(super) embedding_norm: Option<(EmbeddingNormSite, NormalizationModule)>,
    pub(super) embedding_projections: Option<(Linear, Linear)>,
    pub(super) learned_position: Option<nn::LearnedAbsolutePosition>,
    pub(super) blocks: Vec<DenseBlock>,
    pub(super) cache_layers: Vec<usize>,
    pub(super) position_history: bool,
    pub(super) rotary_sections: Option<RotarySections>,
    pub(super) output_norm: NormalizationModule,
    pub(super) output: Linear,
    pub(super) final_softcap: Option<Softcap>,
    pub(super) gain: f32,
    pub(super) gain_rounding: Option<DataType>,
    pub(super) input_vocab: usize,
    pub(super) output_vocab: usize,
    pub(super) max_sequence_length: usize,
    pub(super) source_bindings: Vec<TensorBinding>,
}

#[derive(Clone, Copy)]
pub(super) enum EmbeddingNormSite {
    BeforePosition,
    AfterPosition,
}

impl DenseDecoder {
    pub fn source_context(&self) -> usize {
        self.max_sequence_length
    }

    pub fn set_rotary_sections(&mut self, sections: [usize; 3]) -> Result<()> {
        self.set_rotary_axes(RotarySections::Contiguous(sections))
    }

    /// Recompose height and width as stride-three lanes over temporal
    /// coordinates. Causal layers without RoPE remain unrotated.
    pub fn set_interleaved_rotary_sections(&mut self, sections: [usize; 3]) -> Result<()> {
        self.set_rotary_axes(RotarySections::Interleaved(sections))
    }

    pub(super) fn set_rotary_axes(&mut self, layout: RotarySections) -> Result<()> {
        require(
            "MRoPE position contract",
            self.learned_position.is_none() && !self.position_history && !self.blocks.is_empty(),
            "multi-axis coordinates need rotary-only inputs without one-dimensional history",
        )?;
        let (sections, interleaved) = match layout {
            RotarySections::Contiguous(sections) => (sections, false),
            RotarySections::Interleaved(sections) => (sections, true),
        };
        let pairs = sections.iter().try_fold(0usize, |n, &s| n.checked_add(s));
        let mut active = false;
        for (index, block) in self.blocks.iter().enumerate() {
            let AttentionModule::Causal(block) = &block.attention else {
                return Err(invalid(
                    "MRoPE position contract",
                    format!("layer {index} is not a causal KV owner"),
                ));
            };
            let Some(rotary) = &block.rotary else {
                if interleaved
                    && matches!(block.mask, ResolvedCausalMask::AppendOrder { .. })
                    && block.temp_tuning.is_none()
                {
                    continue;
                }
                return Err(invalid(
                    "MRoPE position contract",
                    format!("layer {index} has no rotary frequencies"),
                ));
            };
            active = true;
            require(
                "MRoPE position contract",
                matches!(block.mask, ResolvedCausalMask::AppendOrder { .. })
                    && block.temp_tuning.is_none()
                    && rotary.layout == RotaryLayout::SplitHalves,
                &format!(
                    "layer {index} requires split-half rotary with physical append-order attention and no scalar position tuning"
                ),
            )?;
            require(
                "rope.dimension_sections",
                pairs == Some(rotary.width / 2),
                &format!(
                    "sections {sections:?} must cover the {} frequency pairs in layer {index}; correct the exported sections or rotary width",
                    rotary.width / 2,
                ),
            )?;
            let half = rotary.width / 2;
            require(
                "rope.dimension_sections",
                !interleaved || fits_interleaved_lanes(sections, half),
                &format!(
                    "sections {sections:?} exceed stride-three lanes in layer {index}; correct the height and width section extents"
                ),
            )?;
        }
        require(
            "MRoPE position contract",
            active,
            "at least one causal layer must use rotary frequencies",
        )?;
        self.rotary_sections = Some(layout);
        Ok(())
    }
    /// Declared original factor roles; executable GGUF admission scans these
    /// against its canonical complete source group before graph publication.
    pub fn rotary_factor_bindings(&self) -> Vec<&TensorBinding> {
        let mut bindings = Vec::new();
        for block in &self.blocks {
            if let AttentionModule::Causal(causal) = &block.attention
                && let Some(rotary) = &causal.rotary
            {
                match &rotary.factors {
                    RotaryFactorParameters::None
                    | RotaryFactorParameters::Yarn { .. }
                    | RotaryFactorParameters::WavelengthRamp(_) => {}
                    RotaryFactorParameters::Static(source) => bindings.push(source.binding()),
                    RotaryFactorParameters::ContextSelected { short, long, .. } => {
                        bindings.push(short.binding());
                        bindings.push(long.binding());
                    }
                }
            }
        }
        bindings
    }

    pub fn new(c: ResolvedDenseModel, max_rotary_bytes: usize) -> Result<Self> {
        let bytes = c
            .layers
            .iter()
            .try_fold(0usize, |sum, layer| {
                let width = match &layer.attention {
                    ResolvedAttention::Causal(causal) => causal.rotary_width.unwrap_or(0),
                    _ => 0,
                };
                (width / 2).checked_mul(4).and_then(|n| sum.checked_add(n))
            })
            .ok_or_else(|| {
                invalid(
                    "rotary constants",
                    "numeric frequency scratch size overflows",
                )
            })?;
        require(
            "rotary constants",
            bytes <= max_rotary_bytes,
            "numeric frequency constants exceed the coarse construction byte limit",
        )?;
        let slot = |slot: &Option<NormalizationWeights>| {
            slot.as_ref()
                .map(|norm| normalization(&c, norm))
                .transpose()
        };
        let post_slot = |slot: &Option<NormalizationWeights>| {
            slot.as_ref()
                .map(|norm| normalization_with_epsilon(&c, norm, c.post_norm_epsilon))
                .transpose()
        };
        let mut blocks = Vec::new();
        let mut cache_layers = Vec::new();
        let mut position_history = false;
        for (ordinal, layer) in c.layers.iter().enumerate() {
            let attention = match &layer.attention {
                ResolvedAttention::Causal(causal) => {
                    let rotary = match (&c.position, causal.rotary_width, causal.extensions.rotary)
                    {
                        (_, None, LayerRotary::None) => None,
                        (
                            PositionEncoding::Rotary {
                                base,
                                scale,
                                layout,
                                factors,
                                cos_sin_scale,
                            },
                            Some(width),
                            layer_rotary,
                        ) => {
                            let (base, scale, use_factors) = match layer_rotary {
                                LayerRotary::Default => (*base, *scale, true),
                                LayerRotary::Custom {
                                    base,
                                    scale,
                                    use_model_factors,
                                } => (base, scale, use_model_factors),
                                LayerRotary::None => unreachable!(),
                            };
                            let (factors, layer_cos_sin_scale) = if !use_factors {
                                (RotaryFactorParameters::None, 1.0)
                            } else {
                                let f = match factors {
                                    RotaryFactors::None => RotaryFactorParameters::None,
                                    RotaryFactors::WavelengthRamp(ramp) => {
                                        RotaryFactorParameters::WavelengthRamp(*ramp)
                                    }
                                    RotaryFactors::Static { source } => {
                                        RotaryFactorParameters::Static(parameter(&c, source)?)
                                    }
                                    RotaryFactors::ContextSelected {
                                        short,
                                        long,
                                        original_context,
                                    } => RotaryFactorParameters::ContextSelected {
                                        short: parameter(&c, short)?,
                                        long: parameter(&c, long)?,
                                        original_context: *original_context,
                                    },
                                    RotaryFactors::Yarn {
                                        orig_ctx,
                                        beta_fast,
                                        beta_slow,
                                        correction_range,
                                    } => RotaryFactorParameters::Yarn {
                                        orig_ctx: *orig_ctx,
                                        beta_fast: *beta_fast,
                                        beta_slow: *beta_slow,
                                        correction_range: *correction_range,
                                    },
                                };
                                (f, *cos_sin_scale)
                            };
                            Some(RotarySpec {
                                width,
                                base,
                                scale,
                                layout: *layout,
                                cos_sin_scale: layer_cos_sin_scale,
                                factors,
                            })
                        }
                        (
                            PositionEncoding::LearnedAbsolute { .. } | PositionEncoding::None,
                            None,
                            _,
                        ) => None,
                        _ => {
                            return Err(invalid(
                                "position encoding",
                                "validated positional policy and layer prefix disagree; rebuild the typed definition",
                            ));
                        }
                    };

                    let weights = &causal.definition;
                    let query_key_normalizer = match &weights.query_key_norm {
                        QueryKeyNorm::PerHeadRms {
                            query,
                            key,
                            epsilon,
                        } => Some(per_head_rms_pair(&c, query, key, *epsilon, 0.)?),
                        QueryKeyNorm::PerHeadOffsetRms {
                            query,
                            key,
                            epsilon,
                            offset,
                        } => Some(per_head_rms_pair(&c, query, key, *epsilon, *offset)?),
                        QueryKeyNorm::None | QueryKeyNorm::PerHeadLayer { .. } => {
                            per_head_layer_scales(
                                &weights.query_key_norm,
                                causal.single_head_layer_norm.as_ref(),
                            )
                            .map(|([query, key], epsilon)| -> Result<QueryKeyNormalizer> {
                                let normalize = |name: Option<&str>| {
                                    name.map(|name| -> Result<NormalizationModule> {
                                        Ok(NormalizationModule::HeadLayer(nn::HeadLayerNorm::new(
                                            parameter(&c, name)?,
                                            epsilon,
                                        )?))
                                    })
                                    .transpose()
                                };
                                Ok(QueryKeyNormalizer {
                                    extent: NormalizationExtent::HeadFeatures,
                                    query: normalize(query)?,
                                    key: normalize(key)?,
                                })
                            })
                            .transpose()?
                        }
                        QueryKeyNorm::FullRms {
                            query,
                            key,
                            epsilon,
                        } => Some(QueryKeyNormalizer {
                            extent: NormalizationExtent::FullProjection,
                            query: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, query)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                            key: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, key)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                        }),
                    };
                    let query_key_normalizer = if let Some((key, epsilon)) =
                        &causal.extensions.weightless_q_weighted_k_rms
                    {
                        Some(QueryKeyNormalizer {
                            extent: NormalizationExtent::HeadFeatures,
                            query: Some(NormalizationModule::WeightlessRms(*epsilon)),
                            key: Some(NormalizationModule::Rms(RmsNorm::new(
                                parameter(&c, key)?,
                                *epsilon,
                                DataType::Float32,
                            )?)),
                        })
                    } else {
                        query_key_normalizer
                    };

                    cache_layers.push(ordinal);
                    AttentionModule::Causal(Box::new(CausalBlock {
                        qkv_clip: weights.qkv_clip,
                        qkv_clip_after_qk_norm: causal.extensions.qkv_clip_after_qk_norm,
                        mask: match &weights.mask {
                            CausalMaskPolicy::AppendOrder { window } => {
                                ResolvedCausalMask::AppendOrder {
                                    window: window.map(SlidingWindowMask::new).transpose()?,
                                }
                            }
                            CausalMaskPolicy::AppendLinearBias { slopes } => {
                                ResolvedCausalMask::AppendLinearBias(nn::LinearDistanceBias::new(
                                    slopes.clone(),
                                )?)
                            }
                            CausalMaskPolicy::PositionOrder { window, slopes } => {
                                position_history = true;
                                ResolvedCausalMask::PositionOrder {
                                    window: window.map(SlidingWindowMask::new).transpose()?,
                                    mask: nn::PositionCausalMask::new(slopes.clone())?,
                                }
                            }
                            CausalMaskPolicy::PrefixWindow { prefix, window } => {
                                position_history = true;
                                ResolvedCausalMask::PrefixWindow(nn::PrefixWindowMask::new(
                                    *prefix, *window,
                                )?)
                            }
                            CausalMaskPolicy::Chunked { chunk_size } => {
                                ResolvedCausalMask::Chunked(ChunkedAttentionMask::new(*chunk_size)?)
                            }
                        },
                        attention_norm: slot(&weights.norm)?,
                        attention_sub_norm: slot(&causal.extensions.attention_sub_norm)?,
                        attention_post_norm: post_slot(&weights.post_norm)?,
                        attention_softcap: c.attention_softcap,
                        qkv: causal.projection.clone(),
                        output: affine(&c, &weights.output)?,
                        query_key_normalizer,
                        post_rotary_qk_normalizer: match &causal.extensions.post_rotary_qk_norm {
                            Some(QueryKeyNorm::PerHeadRms {
                                query,
                                key,
                                epsilon,
                            }) => Some(per_head_rms_pair(&c, query, key, *epsilon, 0.)?),
                            Some(QueryKeyNorm::PerHeadOffsetRms {
                                query,
                                key,
                                epsilon,
                                offset,
                            }) => Some(per_head_rms_pair(&c, query, key, *epsilon, *offset)?),
                            Some(QueryKeyNorm::FullRms {
                                query,
                                key,
                                epsilon,
                            }) => Some(QueryKeyNormalizer {
                                extent: NormalizationExtent::FullProjection,
                                query: Some(NormalizationModule::Rms(RmsNorm::new(
                                    parameter(&c, query)?,
                                    *epsilon,
                                    DataType::Float32,
                                )?)),
                                key: Some(NormalizationModule::Rms(RmsNorm::new(
                                    parameter(&c, key)?,
                                    *epsilon,
                                    DataType::Float32,
                                )?)),
                            }),
                            _ => None,
                        },
                        rotary,
                        temp_tuning: causal.extensions.temp_tuning,
                        post_rotary_qk_norm_epsilon: causal.extensions.post_rotary_qk_norm_epsilon,
                        sinks: causal
                            .extensions
                            .sinks
                            .as_deref()
                            .map(|name| parameter(&c, name))
                            .transpose()?,
                        attn_gate: causal
                            .extensions
                            .attn_gate
                            .as_ref()
                            .map(|binding| affine(&c, binding))
                            .transpose()?,
                        query_heads: weights.query_heads,
                        kv_heads: weights.kv_heads,
                        width: causal.head_width,
                        value_width: causal.value_width,
                        attention_scale: c.attention_scale,
                        attention_value_scale: causal.extensions.attention_value_scale,
                    }))
                }
                ResolvedAttention::Projection {
                    norm,
                    projection,
                    post_norm,
                } => AttentionModule::Projection {
                    norm: slot(norm)?,
                    projection: affine(&c, projection)?,
                    post_norm: post_slot(post_norm)?,
                },
                ResolvedAttention::Absent => AttentionModule::Absent,
            };
            let (loop_post_norm, attention_residual_norm, router_from_block_input) =
                match &layer.attention {
                    ResolvedAttention::Causal(causal) => (
                        slot(&causal.extensions.loop_post_norm)?,
                        slot(&causal.extensions.attention_residual_norm)?,
                        causal.extensions.router_from_block_input,
                    ),
                    _ => (None, None, false),
                };
            let finish = match &layer.finish {
                ResolvedFinish::FeedForward {
                    norm,
                    post_norm,
                    mlp,
                } => FinishModule::FeedForward {
                    norm: slot(norm)?,
                    post_norm: post_slot(post_norm)?,
                    mlp: mlp.as_ref().clone(),
                },
                ResolvedFinish::PreserveInput => FinishModule::PreserveInput,
            };
            blocks.push(DenseBlock {
                residual_gain: c.residual_gain,
                residual: layer.residual,
                attention,
                finish,
                loop_post_norm,
                attention_residual_norm,
                router_from_block_input,
            });
        }
        Ok(Self {
            logits_gain: c.logits_gain,
            input_embedding: parameter(&c, &c.weights.embedding)?,
            embedding_norm: match &c.embedding_norm {
                None => None,
                Some(EmbeddingNormalization::Weights(norm)) => {
                    Some((EmbeddingNormSite::BeforePosition, normalization(&c, norm)?))
                }
                Some(EmbeddingNormalization::WeightsAfterPosition(norm)) => {
                    Some((EmbeddingNormSite::AfterPosition, normalization(&c, norm)?))
                }
                Some(EmbeddingNormalization::UnitRms) => Some((
                    EmbeddingNormSite::BeforePosition,
                    NormalizationModule::WeightlessRms(c.epsilon),
                )),
            },
            embedding_projections: c
                .embedding_projections
                .as_ref()
                .map(|p| -> Result<_> { Ok((affine(&c, &p.input)?, affine(&c, &p.output)?)) })
                .transpose()?,
            learned_position: match &c.position {
                PositionEncoding::LearnedAbsolute {
                    embedding,
                    index_offset,
                } => Some(nn::LearnedAbsolutePosition::with_index_offset(
                    parameter(&c, embedding)?,
                    *index_offset,
                )?),
                PositionEncoding::Rotary { .. } | PositionEncoding::None => None,
            },
            output_norm: normalization(&c, &c.weights.output_norm)?,
            output: affine(&c, &c.weights.output)?,
            final_softcap: c.final_softcap.map(Softcap::new).transpose()?,
            gain: c.embedding_gain,
            gain_rounding: c.embedding_gain_rounding,
            input_vocab: c.input_vocab,
            output_vocab: c.output_vocab,
            max_sequence_length: c.max_sequence_length,
            source_bindings: c.tensors.values().cloned().collect(),
            blocks,
            cache_layers,
            position_history,
            rotary_sections: None,
        })
    }
}
