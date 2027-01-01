use super::*;

pub struct DenseForward<'a> {
    pub(super) capacity: NonZeroUsize,
    pub(super) decoder: &'a DenseDecoder,
    pub(super) rotaries: Vec<Option<Rotary>>,
}

impl DenseDecoder {
    /// Freeze context-dependent positional choices once before graph construction.
    pub fn lower(&self, effective_context: std::num::NonZeroUsize) -> Result<DenseForward<'_>> {
        if effective_context.get() > self.max_sequence_length {
            return Err(invalid(
                "task context",
                format!(
                    "effective capacity {} exceeds original source_context {}; lower the task cap or use the complete source declaration",
                    effective_context.get(),
                    self.max_sequence_length
                ),
            ));
        }
        let rotaries = self
            .blocks
            .iter()
            .map(|b| match &b.attention {
                AttentionModule::Causal(causal) => causal
                    .rotary
                    .as_ref()
                    .map(|r| {
                        let mut rotary = r.lower(effective_context)?;
                        rotary.sections = self.rotary_sections;
                        Ok(rotary)
                    })
                    .transpose(),
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DenseForward {
            capacity: effective_context,
            decoder: self,
            rotaries,
        })
    }
}

impl Module for DenseForward<'_> {
    type Inputs = DenseInputs;
    type Outputs = DenseOutputs;
    fn forward(&self, op: &mut OpBuilder<'_>, input: DenseInputs) -> Result<DenseOutputs> {
        self.forward_with_logits_indices(op, input, None)
    }
}

impl DenseDecoder {
    /// Whether indexed causal reads can represent all cache layers.
    pub fn supports_fixed_attention(&self) -> bool {
        self.uses_append_order()
            && self.cache_layers.iter().all(|&i| {
                let AttentionModule::Causal(layer) = &self.blocks[i].attention else {
                    return false;
                };
                layer.sinks.is_none()
                    && matches!(layer.mask, ResolvedCausalMask::AppendOrder { .. })
            })
    }

    pub(super) fn validate_attention_inputs(&self, fixed: bool, masked: bool) -> Result<()> {
        if fixed {
            require(
                "fixed KV",
                self.supports_fixed_attention(),
                "requires contiguous append-order attention without learned sinks. Use the dynamic cache for this graph",
            )?;
        }
        if masked && !self.supports_attention_mask() {
            return Err(invalid(
                "attention_mask",
                "external key padding requires a causal attention layer. Omit attention_mask for this graph",
            ));
        }
        Ok(())
    }

    pub fn is_dense_causal(&self) -> bool {
        !self.blocks.is_empty()
            && self.blocks.iter().all(|block| {
                matches!(block.attention, AttentionModule::Causal(_))
                    && !matches!(&block.finish, FinishModule::FeedForward { mlp, .. } if mlp.is_routed())
            })
    }

    /// A key validity input can restrict every causal reader in this stack.
    /// It leaves the append order and all explicit coordinates unchanged.
    pub fn supports_attention_mask(&self) -> bool {
        !self.cache_layers.is_empty()
    }

    pub(super) fn uses_append_order(&self) -> bool {
        !self.position_history
            && !self.cache_layers.is_empty()
            && self.cache_layers.iter().all(|&i| {
                matches!(
                    &self.blocks[i].attention,
                    AttentionModule::Causal(layer)
                        if matches!(layer.mask, ResolvedCausalMask::AppendOrder { .. } | ResolvedCausalMask::AppendLinearBias(_) | ResolvedCausalMask::Chunked(_))
                )
            })
    }

    pub fn speculative_trunk_layers(&self) -> Option<usize> {
        // Append-order causal attention (including a sliding window) and
        // token-local dense blocks cannot observe a future proposal row.
        (self.is_dense_causal() && self.uses_append_order()).then_some(self.blocks.len())
    }
}

impl DenseForward<'_> {
    /// Declare actual prior coordinates when this mask depends on them.
    /// Pass the same batch and past symbols as the KV declarations.
    pub fn position_history_input(
        &self,
        graph: &mut GraphBuilder,
        batch: nxrt_ir::Dim,
        past: nxrt_ir::Dim,
    ) -> Result<Option<PositionHistory>> {
        if !self.decoder.position_history {
            return Ok(None);
        }
        if !matches!(past, nxrt_ir::Dim::Symbolic(_)) {
            return Err(invalid(
                "position history",
                "use the same symbolic past length as the append cache",
            ));
        }
        let history = graph.coordinate_history(batch, past, self.capacity)?;
        Ok(Some(PositionHistory(PositionHistoryValue::Declared(
            history,
        ))))
    }

    /// Ordered participating source layers and their exact logical KV geometry.
    pub fn cache_specs(
        &self,
        batch: nxrt_ir::Dim,
    ) -> impl Iterator<Item = Result<(usize, KvSpec)>> + '_ {
        self.decoder.cache_layers.iter().map(move |&i| {
            let AttentionModule::Causal(layer) = &self.decoder.blocks[i].attention else {
                return Err(invalid(
                    "cache participants",
                    format!("original source layer {i} is not its validated causal cache owner"),
                ));
            };
            let positive = |size| {
                NonZeroUsize::new(size).ok_or_else(|| {
                    invalid(
                        "cache geometry",
                        format!("source layer {i} must have positive KV head counts and widths"),
                    )
                })
            };
            let shape = KvSpec {
                batch,
                heads: positive(layer.kv_heads)?,
                key_width: positive(layer.width)?,
                value_width: positive(layer.value_width)?,
                capacity: self.capacity,
            };
            Ok((i, shape))
        })
    }

    pub(super) fn forward_with_logits_indices(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs,
        logits_indices: Option<&Value>,
    ) -> Result<DenseOutputs> {
        self.forward_with_inputs(
            op,
            input,
            Readout::Vocabulary(logits_indices),
            None,
            None,
            None,
        )
    }

    /// Restrict reads with Boolean or INT32/INT64 key validity [batch, keys].
    /// Append banks use past + new rows. Linear indexed banks use capacity,
    /// with the written prefix derived from positions independently of padding.
    /// Masked rows are still written and keep their absolute positions.
    pub fn forward_with_padding(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs,
        padding: &Value,
    ) -> Result<DenseOutputs> {
        self.forward_with_inputs(
            op,
            input,
            Readout::Vocabulary(None),
            Some(padding),
            None,
            None,
        )
    }

    /// Compose the same decoder stack with immutable KV versions in a caller's
    /// graph. Supply one state per causal block. A Boolean mask can further
    /// restrict the layer rules. Coordinate rules take Boolean key validity
    /// [B,1,1,L]. A plain append-order reader also accepts FP32 bias.
    /// Optional INT64 logits indices select segment rows before projection.
    /// Supply [rows] for a shared selection or [batch, rows] for independent lanes.
    pub fn forward_with_history(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs<KvState>,
        mask: Option<Value>,
        logits_indices: Option<&Value>,
    ) -> Result<DenseOutputs<KvState>> {
        require(
            "opaque KV history",
            !self.decoder.cache_layers.is_empty(),
            "supply at least one causal attention block",
        )?;
        let embeddings = self.validate_sequence(op, &input)?;
        if !self.decoder.position_history && self.decoder.rotary_sections.is_none() {
            require(
                "opaque KV positions",
                embeddings.rank() == 3
                    && op.type_info(&input.positions)?.is_some_and(|p| {
                        p.dtype == DataType::Int64 && p.shape[..] == embeddings.shape[..2]
                    }),
                "supply INT64 [batch,tokens] positions matching the embedding rows",
            )?;
        }
        self.forward_stack(
            op,
            input,
            Readout::Vocabulary(logits_indices),
            StackMask::Attention(mask),
            None,
            None,
        )
    }

    pub(super) fn validate_sequence<'a, C>(
        &self,
        op: &'a OpBuilder<'_>,
        input: &DenseInputs<C>,
    ) -> Result<&'a nxrt_shape_inference::TypeInfo> {
        let decoder = self.decoder;
        let embeddings = op.type_info(&input.embeddings)?.ok_or_else(|| {
            invalid(
                "embedding dtype",
                "dense computation requires declared Float32 embeddings before graph construction",
            )
        })?;
        let embedding_dtype = embeddings.dtype;
        if embedding_dtype != DataType::Float32 {
            return Err(invalid(
                "embedding dtype",
                format!(
                    "dense computation is Float32, got {embedding_dtype:?}; explicitly cast actual embeddings before invoking the module"
                ),
            ));
        }
        let positions = op.type_info(&input.positions)?;
        if decoder.rotary_sections.is_some() {
            require(
                "MRoPE position_ids",
                embeddings.rank() == 3
                    && positions.is_some_and(|p| {
                        p.dtype == DataType::Int64
                            && p.rank() == 3
                            && p.shape[0].as_const() == Some(3)
                            && p.shape[1..] == embeddings.shape[..2]
                    }),
                "supply INT64 [3, batch, tokens] in temporal, height, width order with the same batch and tokens as the embeddings",
            )?;
        }
        if let Some(position) = &decoder.learned_position
            && !decoder.position_history
        {
            position.validate_ids(op, &input.positions)?;
        }
        require(
            "cache participants",
            input.caches.len() == decoder.cache_layers.len(),
            &format!(
                "actual {} histories differ from ordered causal source participants {:?}; do not fabricate cache ports for absent or projection stages",
                input.caches.len(),
                decoder.cache_layers
            ),
        )?;
        match (decoder.position_history, &input.position_history) {
            (true, Some(history)) => {
                history.validate_coordinates(op, &input.positions)?;
                let positions = positions.expect("position type checked above");
                if embeddings.rank() != 3
                    || embeddings.shape[0] != positions.shape[0]
                    || embeddings.shape[1] != positions.shape[1]
                {
                    return Err(invalid(
                        "position coordinates",
                        format!(
                            "embedding {:?} and positions {:?} must share actual batch/tokens extents or symbols",
                            embeddings.shape, positions.shape
                        ),
                    ));
                }
            }
            (false, None) => {}
            (required, actual) => {
                return Err(invalid(
                    "position history",
                    format!(
                        "resolved mask requires_history={required}, actual history present={}; supply exactly the declared history state, never auto-fill it",
                        actual.is_some()
                    ),
                ));
            }
        }
        Ok(embeddings)
    }

    pub(super) fn forward_with_inputs(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs,
        readout: Readout<'_>,
        attention_mask: Option<&Value>,
        residuals: Option<&mut Vec<Value>>,
        visual_residuals: Option<(&Value, &[Value])>,
    ) -> Result<DenseOutputs> {
        let decoder = self.decoder;
        let embeddings = self.validate_sequence(op, &input)?;
        let positions = op.type_info(&input.positions)?;
        let batch = embeddings
            .shape
            .first()
            .and_then(|dim| {
                dim.as_symbol().map(nxrt_ir::Dim::Symbolic).or_else(|| {
                    usize::try_from(dim.as_const()?)
                        .ok()
                        .map(nxrt_ir::Dim::Static)
                })
            })
            .ok_or_else(|| invalid("embeddings", "supply a batched embedding tensor"))?;
        let mut indexed = None;
        for (cache, spec) in input.caches.iter().zip(self.cache_specs(batch)) {
            let (layer, spec) = spec?;
            let fixed = cache.check_dense_layer(op, layer, spec)?;
            if indexed
                .replace(fixed)
                .is_some_and(|previous| previous != fixed)
            {
                return Err(invalid(
                    "cache participants",
                    "use a consistent indexed or append policy across this dense forward",
                ));
            }
        }
        let fixed = indexed.unwrap_or(false);
        decoder.validate_attention_inputs(fixed, attention_mask.is_some())?;
        if fixed {
            if let Some(mask) = attention_mask {
                require(
                    "fixed KV padding",
                    op.type_info(mask)?.is_some_and(|ty| {
                        ty.rank() == 2
                            && ty.shape[0] == embeddings.shape[0]
                            && ty.shape[1] == nxrt_ir::Dim::Static(self.capacity.get()).into()
                    }),
                    &format!(
                        "supply [batch, {}] key validity covering all indexed slots, including unused ones",
                        self.capacity
                    ),
                )?;
            }
            require(
                "fixed KV positions",
                embeddings.rank() == 3
                    && positions.is_some_and(|p| {
                        p.dtype == DataType::Int64 && p.shape[..] == embeddings.shape[..2]
                    }),
                "supply INT64 [batch, tokens] positions matching the embeddings for contiguous indexed KV writes",
            )?;
        }
        if let Some(history) = &input.position_history {
            history.validate_caches(op, &input.caches)?;
        }
        self.forward_stack(
            op,
            input,
            readout,
            StackMask::Tensor {
                indexed: fixed,
                padding: attention_mask,
            },
            residuals,
            visual_residuals,
        )
    }

    pub(super) fn forward_stack<C: LayerHistory>(
        &self,
        op: &mut OpBuilder<'_>,
        input: DenseInputs<C>,
        readout: Readout<'_>,
        mask: StackMask<'_>,
        mut residuals: Option<&mut Vec<Value>>,
        visual_residuals: Option<(&Value, &[Value])>,
    ) -> Result<DenseOutputs<C>> {
        let decoder = self.decoder;
        let position_history = input
            .position_history
            .as_ref()
            .map(|history| history.append(op, &input.positions))
            .transpose()?;
        let mut hidden = if decoder.gain == 1. {
            input.embeddings
        } else if let Some(dtype) = decoder.gain_rounding {
            let rounded = op.onnx(
                "Cast",
                &[Input::F32(decoder.gain)],
                &[("to", Attribute::Int(i64::from(dtype.to_onnx())))],
            )?;
            let gain = op.cast(&rounded, DataType::Float32)?;
            op.mul(&input.embeddings, &gain)?
        } else {
            op.onnx(
                "Mul",
                &[Input::Value(&input.embeddings), Input::F32(decoder.gain)],
                &[],
            )?
        };
        if let Some((project_input, _)) = &decoder.embedding_projections {
            hidden = op.with_scope("project_in", |op| project_input.forward(op, hidden))?;
        }
        if let Some((EmbeddingNormSite::BeforePosition, emb_norm)) = &decoder.embedding_norm {
            hidden = op.with_scope("embedding_norm", |op| emb_norm.forward(op, hidden))?;
        }
        if let Some(position) = &decoder.learned_position {
            let ids = if decoder.position_history {
                op.position_cast(&input.positions, DataType::Int64)?
            } else {
                input.positions.clone()
            };
            let positional = position.forward(op, ids)?;
            hidden = op.add(&hidden, &positional)?;
        }
        if let Some((EmbeddingNormSite::AfterPosition, emb_norm)) = &decoder.embedding_norm {
            hidden = op.with_scope("embedding_norm", |op| emb_norm.forward(op, hidden))?;
        }
        let (fixed, attn_mask_4d) = match mask {
            StackMask::Tensor { indexed, padding } => (
                indexed
                    .then(|| super::super::fixed_attention::Positions::new(op, &input.positions))
                    .transpose()?,
                padding.map(|mask| op.kv_padding(mask)).transpose()?,
            ),
            StackMask::Attention(mask) => (None, mask),
        };
        let visual_locations = visual_residuals
            .map(|(mask, _)| crate::models::embedding::mask_indices(op, mask))
            .transpose()?;
        let mut caches = Vec::new();
        let mut supplied = input.caches.into_iter();
        let hidden = op.with_scope("model", |op| {
            for (layer_idx, (block, rotary)) in
                decoder.blocks.iter().zip(&self.rotaries).enumerate()
            {
                let cache = if matches!(block.attention, AttentionModule::Causal(_)) {
                    supplied.next()
                } else {
                    None
                };
                let result = op.with_scope(format!("layers.{layer_idx}"), |op| {
                    block.forward(
                        op,
                        BlockInputs {
                            hidden: hidden.clone(),
                            positions: input.positions.clone(),
                            cache,
                            position_history: position_history.as_ref().map(|h| h.value().clone()),
                            attention_mask: attn_mask_4d.clone(),
                            fixed: fixed.clone(),
                        },
                        rotary.as_ref(),
                    )
                })?;
                hidden = result.hidden;
                if let Some((_, features)) = visual_residuals
                    && let Some(feature) = features.get(layer_idx)
                    && let Some(locations) = &visual_locations
                {
                    hidden =
                        op.with_scope(format!("layers.{layer_idx}/visual_residual"), |op| {
                            crate::models::embedding::add_indexed_rows(
                                op, hidden, locations, feature,
                            )
                        })?;
                }
                if let Some(residuals) = residuals.as_mut() {
                    residuals.push(hidden.clone());
                }
                if let Some(cache) = result.cache {
                    caches.push(cache);
                }
            }
            let hidden = op.with_scope("norm", |op| decoder.output_norm.forward(op, hidden))?;
            match &decoder.embedding_projections {
                Some((_, project_output)) => {
                    op.with_scope("project_out", |op| project_output.forward(op, hidden))
                }
                None => Ok(hidden),
            }
        })?;
        let logits = match readout {
            Readout::Hidden => hidden.clone(),
            Readout::Marked(head, positions, valid) => {
                head.forward(op, &hidden, positions, valid)?
            }
            Readout::Vocabulary(logits_indices) => op.with_scope("lm_head", |op| {
                let logits_hidden = select_logits_hidden(op, &hidden, logits_indices)?;
                let logits = decoder.output.forward(op, logits_hidden)?;
                let logits = apply_gain(op, logits, decoder.logits_gain)?;
                match &decoder.final_softcap {
                    Some(cap) => cap.forward(op, logits),
                    None => Ok(logits),
                }
            })?,
        };
        Ok(DenseOutputs {
            logits,
            hidden,
            caches,
            position_history,
        })
    }
}
