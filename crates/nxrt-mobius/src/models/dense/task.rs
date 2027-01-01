use super::*;

#[derive(Clone, Copy, Default)]
pub struct CausalLMTask {
    pub options: crate::models::decoder::TaskOptions,
}

#[derive(Default)]
pub(super) struct ResidualProfile<'a> {
    pub(super) tap_layers: &'a [usize],
    pub(super) visual_features: usize,
}

impl CausalLMTask {
    /// Build an opaque KV graph. Each attention layer consumes past.i and
    /// publishes present.i, indexed by source block. Optionally supply a
    /// name for INT64 [batch,total_tokens] key validity across the full
    /// history. Padding restricts reads and does not suppress appends.
    /// Coordinate rules take INT32 position_ids and an opaque
    /// past_position_history bundle. Publish present_position_history
    /// together with the matching KV versions. Padding follows the same
    /// chronological key axis, including gaps and repeated coordinates.
    pub fn build_with_history(
        self,
        module: &DenseDecoder,
        limits: Limits,
        ports: DenseHistoryOptions<'_>,
    ) -> Result<nxrt_ir::Graph> {
        let attention_mask_input = ports.attention_mask_input;
        module.validate_attention_inputs(false, attention_mask_input.is_some())?;
        let capacity =
            std::num::NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let tokens = graph.symbol("tokens")?;
        let (embeddings, positions) = self.sequence_inputs(&mut graph, module, batch, tokens)?;
        let padding = Self::padding_input(&mut graph, batch, attention_mask_input)?
            .map(|input| graph.ops().kv_padding(&input))
            .transpose()?;
        let (coordinates, position_history) = if module.position_history {
            let past = graph.symbol("past_tokens")?;
            let input = graph.bundle_input(
                "past_position_history",
                BundleSpec {
                    schema: "pkg.nxrt.position_history.v1".into(),
                    fields: vec![BundleField {
                        name: "positions".into(),
                        dtype: DataType::Int32,
                        shape: vec![batch, past],
                    }],
                },
            )?;
            let positions = input.read(&mut graph.ops())?.remove(0);
            (
                Some(input),
                Some(PositionHistory::new(&graph.ops(), positions)?),
            )
        } else {
            (None, None)
        };
        let caches = module
            .cache_layers
            .iter()
            .map(|i| graph.kv_state_input(&format!("past.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let indices = ports.logits_rows.input(&mut graph, batch)?;
        let result = lowered.forward_with_history(
            &mut graph.ops(),
            DenseInputs {
                embeddings,
                positions,
                caches,
                position_history,
            },
            padding,
            indices.as_ref(),
        )?;
        if let Some(input) = coordinates {
            let next = result.position_history.ok_or_else(|| {
                invalid(
                    "position history",
                    "missing successor for the coordinate bundle",
                )
            })?;
            graph.bundle_append_output("present_position_history", &input, 1, next.value())?;
        }
        graph.output("logits", &result.logits)?;
        if ports.output_hidden_state {
            graph.output("last_hidden_state", &result.hidden)?;
        }
        require(
            "opaque KV history",
            result.caches.len() == module.cache_layers.len(),
            "each attention block must return exactly one successor. Check block state threading",
        )?;
        for (i, state) in module.cache_layers.iter().zip(result.caches) {
            graph.kv_state_output(&format!("present.{i}"), &state)?;
        }
        graph.finish()
    }

    pub(super) fn padding_input(
        graph: &mut GraphBuilder,
        batch: nxrt_ir::Dim,
        name: Option<&str>,
    ) -> Result<Option<Value>> {
        name.map(|name| {
            let total = graph.symbol("total_tokens")?;
            graph.input(name, DataType::Int64, vec![batch, total])
        })
        .transpose()
    }

    pub(super) fn sequence_inputs(
        self,
        graph: &mut GraphBuilder,
        module: &DenseDecoder,
        batch: nxrt_ir::Dim,
        tokens: nxrt_ir::Dim,
    ) -> Result<(Value, Value)> {
        let input = match self.options.sequence_source {
            nxrt_metadata::SequenceInputKind::TokenIds => {
                let ids = graph.input("input_ids", DataType::Int64, vec![batch, tokens])?;
                let mut op = graph.ops();
                op.with_scope("model/embed_tokens", |op| {
                    crate::models::embedding::TokenEmbedding::new(module.input_embedding.clone())?
                        .forward(op, ids)
                })?
            }
            nxrt_metadata::SequenceInputKind::InputsEmbeds => graph.input(
                "inputs_embeds",
                DataType::Float32,
                vec![
                    batch,
                    tokens,
                    module.input_embedding.binding().logical_shape[1].into(),
                ],
            )?,
        };
        let positions = graph.input(
            "position_ids",
            if module.position_history {
                DataType::Int32
            } else {
                DataType::Int64
            },
            if module.rotary_sections.is_some() {
                vec![3.into(), batch, tokens]
            } else {
                vec![batch, tokens]
            },
        )?;
        Ok((input, positions))
    }

    pub fn build(self, module: &DenseDecoder, limits: Limits) -> Result<BuiltModel> {
        self.build_with_logits_indices(module, limits, None)
    }

    pub fn build_with_logits_indices(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
    ) -> Result<BuiltModel> {
        self.build_with_inputs(module, limits, logits_indices_input, None)
    }

    pub fn build_with_inputs(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
    ) -> Result<BuiltModel> {
        self.build_profile(
            module,
            limits,
            logits_indices_input,
            attention_mask_input,
            false,
        )
        .map(|(model, _)| model)
    }
    /// Build fixed-capacity attention, returning graph-local post-block residuals.
    pub fn build_fixed_with_residuals(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices: Option<&str>,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        self.build_profile(module, limits, logits_indices, None, true)
    }

    pub(crate) fn build_profile(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
        fixed: bool,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        self.build_profile_with_taps(
            module,
            limits,
            logits_indices_input,
            attention_mask_input,
            fixed,
            &[],
        )
    }

    pub fn build_profile_with_taps(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
        fixed: bool,
        tap_layers: &[usize],
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        self.build_residual_profile(
            module,
            limits,
            logits_indices_input,
            attention_mask_input,
            fixed,
            ResidualProfile {
                tap_layers,
                ..ResidualProfile::default()
            },
        )
    }

    /// Add packed visual features to the masked token rows after each of the
    /// first `feature_count` blocks. Supply zero feature rows and an all-false
    /// mask for text-only steps.
    pub fn build_with_visual_residuals(
        self,
        module: &DenseDecoder,
        limits: Limits,
        feature_count: NonZeroUsize,
    ) -> Result<BuiltModel> {
        self.build_residual_profile(
            module,
            limits,
            None,
            None,
            false,
            ResidualProfile {
                visual_features: feature_count.get(),
                ..ResidualProfile::default()
            },
        )
        .map(|(model, _)| model)
    }

    pub(super) fn build_residual_profile(
        self,
        module: &DenseDecoder,
        limits: Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
        fixed: bool,
        profile: ResidualProfile<'_>,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        let ResidualProfile {
            tap_layers,
            visual_features,
        } = profile;
        if visual_features != 0 {
            require(
                "visual residuals",
                module.rotary_sections.is_some()
                    && self.options.sequence_source
                        == nxrt_metadata::SequenceInputKind::InputsEmbeds
                    && visual_features <= module.blocks.len()
                    && module.embedding_projections.is_none(),
                "supply prepared embeddings with three-axis positions, no embedding projection and at most one visual feature stream per block",
            )?;
        }
        if !tap_layers.is_empty() {
            require(
                "hidden_tap_layers",
                module.speculative_trunk_layers().is_some()
                    && tap_layers
                        .iter()
                        .all(|&layer| layer > 0 && layer < module.blocks.len())
                    && tap_layers.windows(2).all(|pair| pair[0] < pair[1]),
                "supply strictly increasing block-input indices after the embedding stage for a causal decoder with block-input taps",
            )?;
        }
        module.validate_attention_inputs(fixed, attention_mask_input.is_some())?;
        // A generated decoder step supplies [batch, past + query] validity.
        // A caller composing an indexed graph can instead bind all slots.
        require(
            "attention_mask_input",
            !fixed || attention_mask_input.is_none(),
            "the decoder step mask covers past + query rows. Use DenseForward::forward_with_padding for capacity-wide indexed validity or choose append KV",
        )?;
        let capacity =
            std::num::NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let bounded_append = !fixed
            && !module.cache_layers.is_empty()
            && !module.position_history
            && self.options.sequence_source == nxrt_metadata::SequenceInputKind::TokenIds
            && module.cache_layers.iter().all(|&layer| {
                matches!(
                    &module.blocks[layer].attention,
                    AttentionModule::Causal(layer)
                        if matches!(layer.mask, ResolvedCausalMask::AppendOrder { window: None })
                )
            });
        if bounded_append {
            require(
                "task context",
                i64::try_from(capacity.get()).is_ok(),
                "bounded append context must fit an INT64 extent; reduce the configured context",
            )?;
        }
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let batch = if fixed {
            1.into()
        } else {
            graph.symbol("batch")?
        };
        let tokens = graph.symbol("tokens")?;
        let past = graph.symbol("past_tokens")?;
        let (input, positions) = self.sequence_inputs(&mut graph, module, batch, tokens)?;
        let logits_indices = logits_indices_input
            .map_or(LogitsRows::All, LogitsRows::Shared)
            .input(&mut graph, batch)?;
        let attention_mask = Self::padding_input(&mut graph, batch, attention_mask_input)?;
        let visual = if visual_features == 0 {
            None
        } else {
            let mask = graph.input("visual_pos_mask", DataType::Bool, vec![batch, tokens])?;
            let rows = graph.symbol("visual_rows")?;
            let width = module.input_embedding.binding().logical_shape[1].into();
            let features = (0..visual_features)
                .map(|i| {
                    graph.input(
                        &format!("deepstack_features.{i}"),
                        DataType::Float32,
                        vec![rows, width],
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            Some((mask, features))
        };
        let history_state = lowered.position_history_input(&mut graph, batch, past)?;
        let mut caches = Vec::new();
        let mut cache_states = Vec::new();
        for spec in lowered.cache_specs(batch) {
            let (i, shape) = spec?;
            let name = format!("decoder_kv.{i}");
            let cache = if fixed {
                graph.indexed_kv_input(&name, i, shape, nxrt_metadata::StateAliasing::Permitted)?
            } else {
                graph.decoder_kv_input(&name, i, shape, past, bounded_append)?
            };
            caches.push(cache.clone());
            cache_states.push(cache);
        }
        let mut residuals = Vec::new();
        let result = lowered.forward_with_inputs(
            &mut graph.ops(),
            DenseInputs {
                embeddings: input,
                positions,
                caches,
                position_history: history_state.clone(),
            },
            Readout::Vocabulary(logits_indices.as_ref()),
            attention_mask.as_ref(),
            (fixed || !tap_layers.is_empty()).then_some(&mut residuals),
            visual
                .as_ref()
                .map(|(mask, features)| (mask, features.as_slice())),
        )?;
        if !tap_layers.is_empty() {
            // Block N consumes the residual left after block N-1, not the
            // normalized input to attention or the final model norm.
            let inputs: Vec<Input<'_>> = tap_layers
                .iter()
                .map(|&layer| (&residuals[layer - 1]).into())
                .collect();
            let taps = graph
                .ops()
                .onnx("Concat", &inputs, &[("axis", Attribute::Int(-1))])?;
            graph.output("hidden_tap_features", &taps)?;
        }
        let residuals = if fixed {
            residuals
                .iter()
                .map(|value| graph.check(value))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        graph.output("logits", &result.logits)?;
        graph.output("last_hidden_state", &result.hidden)?;
        if cache_states.len() != result.caches.len() {
            return Err(invalid(
                "cache participants",
                "forward must return one K/V pair per declared source layer",
            ));
        }
        for (state, cache) in cache_states.iter().zip(result.caches) {
            graph.kv_output(state, &cache)?;
        }
        if let Some(state) = &history_state {
            let next = result.position_history.ok_or_else(|| {
                invalid(
                    "position history",
                    "position-ordered forward must return its typed coordinate successor",
                )
            })?;
            state.bind(&mut graph, &next)?;
        }
        let (graph, groups) = graph.finish_component()?.into_parts();
        let mut groups = groups.into_iter();
        let history_group = if history_state.is_some() {
            Some(groups.next().ok_or_else(|| {
                invalid(
                    "position history",
                    "the finalized component lost its coordinate carry",
                )
            })?)
        } else {
            None
        };
        let mut cache_group = groups.next().map(|mut first| {
            first.name = "decoder_kv".into();
            first.ports.extend(groups.flat_map(|group| group.ports));
            if !fixed && !module.position_history {
                first.reuse = nxrt_metadata::StateReuse {
                    prefix_reusable: true,
                    evictable_prefix: true,
                };
            }
            first
        });
        let mut decoder = head_major_decoder_io(
            self.options.sequence_source,
            cache_group
                .as_ref()
                .map_or(&[], |group| group.ports.as_slice()),
        );
        decoder.logits_indices_input = logits_indices_input.map(str::to_owned);
        decoder.attention_mask_input = attention_mask_input.map(str::to_owned);
        if !tap_layers.is_empty() {
            decoder.auxiliary_outputs.push("hidden_tap_features".into());
        }
        if let [layer] = module.cache_layers.as_slice()
            && let AttentionModule::Causal(attention) = &module.blocks[*layer].attention
            && matches!(attention.mask, ResolvedCausalMask::PrefixWindow(_))
        {
            decoder.kv_ownership = Some(nxrt_metadata::KvOwnership::Owned);
            let group = cache_group.as_mut().ok_or_else(|| {
                invalid(
                    "cache participants",
                    "prefix-window attention requires a declared K/V pair",
                )
            })?;
            group.kind = nxrt_metadata::StateKind::SlidingAttention;
            group.update = Some(nxrt_metadata::StateUpdate::Append);
        }
        decoder.state_groups.extend(cache_group);
        if !fixed && history_group.is_none() {
            declare_sliding_groups(&mut decoder, module);
        }
        if let Some(group) = history_group {
            decoder.state_pairs = Some(vec![nxrt_metadata::LoopStatePair {
                input: "past_position_history".into(),
                output: "present_position_history".into(),
            }]);
            decoder.state_groups.push(group);
        }
        Ok((
            BuiltModel {
                input_embedding: module.input_embedding.binding().clone(),
                decoder,
                graph,
                source_bindings: module.source_bindings.clone(),
                input_vocab: module.input_vocab,
                output_vocab: module.output_vocab,
                max_sequence_length: capacity.get(),
            },
            residuals,
        ))
    }

    /// Score marked rows in one unpadded prompt, without a vocabulary
    /// projection or persistent state. Positions and masks are [1, options].
    pub fn build_marked_decision(
        self,
        module: &DenseDecoder,
        head: &super::super::decision::MarkedScalarDecision,
        limits: Limits,
    ) -> Result<nxrt_ir::Graph> {
        let capacity =
            NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
        let options = graph.symbol("options")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), tokens])?;
        let positions = graph.input("opt_positions", DataType::Int64, vec![1.into(), options])?;
        let mask = graph.input("opt_mask", DataType::Bool, vec![1.into(), options])?;
        let mut op = graph.ops();
        let (input, _) = Self::prefill(&mut op, module, &ids)?;
        let result = lowered.forward_with_inputs(
            &mut op,
            input,
            Readout::Marked(head, &positions, &mask),
            None,
            None,
            None,
        )?;
        graph.output("logits", &result.logits)?;
        graph.finish()
    }

    pub(super) fn prefill(
        op: &mut OpBuilder<'_>,
        module: &DenseDecoder,
        input_ids: &Value,
    ) -> Result<(DenseInputs, Value)> {
        let pos_dtype = if module.position_history {
            DataType::Int32
        } else {
            DataType::Int64
        };
        let (length, positions) =
            super::super::decision::prefill_positions(op, input_ids, pos_dtype)?;
        let position_history = if module.position_history {
            let empty = super::super::decision::zero_tensor(op, &[1, 0], DataType::Int32)?;
            Some(PositionHistory::new(op, empty)?)
        } else {
            None
        };
        let mut caches = Vec::with_capacity(module.cache_layers.len());
        for &i in &module.cache_layers {
            let AttentionModule::Causal(layer) = &module.blocks[i].attention else {
                return Err(invalid(
                    "cache participants",
                    format!("original source layer {i} is not its validated causal cache owner"),
                ));
            };
            let key = super::super::decision::zero_tensor(
                op,
                &[1, layer.kv_heads as i64, 0, layer.width as i64],
                DataType::Float32,
            )?;
            let value = super::super::decision::zero_tensor(
                op,
                &[1, layer.kv_heads as i64, 0, layer.value_width as i64],
                DataType::Float32,
            )?;
            caches.push(op.transient_kv(key, value)?);
        }
        let embeddings = op.with_scope("model/embed_tokens", |op| {
            crate::models::embedding::TokenEmbedding::new(module.input_embedding.clone())?
                .forward(op, input_ids.clone())
        })?;
        Ok((
            DenseInputs {
                embeddings,
                positions,
                caches,
                position_history,
            },
            length,
        ))
    }

    /// Build a prefill-only non-generative decision graph emitting calibrated
    /// `probabilities: float32 [options]` with zero KV state ports.
    pub fn build_decision(
        self,
        module: &DenseDecoder,
        head: &super::super::decision::DecisionHeadSpec,
        limits: Limits,
    ) -> Result<super::super::decision::BuiltDecisionModel> {
        let capacity =
            std::num::NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let tokens = graph.symbol("tokens")?;
        let input_ids = graph.input("input_ids", DataType::Int64, vec![1.into(), tokens])?;
        let option_count = if head.needs_option_count() {
            Some(graph.input("option_count", DataType::Int64, vec![1.into()])?)
        } else {
            None
        };
        let mut op = graph.ops();
        let (input, length) = Self::prefill(&mut op, module, &input_ids)?;
        let last_idx = op.onnx("Sub", &[(&length).into(), Input::Ints(&[1])], &[])?;
        let logits_indices = match head {
            super::super::decision::DecisionHeadSpec::KevPointer { .. } => None,
            super::super::decision::DecisionHeadSpec::LogitLabels { .. } => Some(&last_idx),
        };
        let result = lowered.forward_with_logits_indices(&mut op, input, logits_indices)?;
        let probabilities = super::super::decision::apply_decision_head(
            &mut op,
            &input_ids,
            &last_idx,
            &result.logits,
            option_count.as_ref(),
            head,
        )?;
        graph.output("probabilities", &probabilities)?;
        Ok(super::super::decision::BuiltDecisionModel {
            graph: graph.finish()?,
            source_bindings: module.source_bindings.clone(),
            input_vocab: module.input_vocab,
            max_sequence_length: capacity.get(),
            needs_option_count: head.needs_option_count(),
        })
    }
}
