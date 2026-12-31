//! Feature extraction for a single unpadded causal prompt.
use super::*;

#[derive(Clone)]
struct Prompt;
impl LayerHistory for Prompt {
    fn attend(
        &self,
        layer: &CausalBlock,
        op: &mut OpBuilder<'_>,
        [q, k, v]: [Value; 3],
        _: &BlockInputs<Self>,
    ) -> Result<(Value, Self)> {
        require(
            "prompt attention",
            matches!(layer.mask, ResolvedCausalMask::AppendOrder { window: None })
                && layer.sinks.is_none()
                && layer.attention_softcap.is_none(),
            "expected full causal attention without sinks or softcap",
        )?;
        let (q, scale) = op.attention_scale(q, layer.attention_scale)?;
        let mut attrs = vec![
            ("is_causal", Attribute::Int(1)),
            ("q_num_heads", Attribute::Int(layer.query_heads as i64)),
            ("kv_num_heads", Attribute::Int(layer.kv_heads as i64)),
        ];
        if let Some(s) = scale {
            attrs.push(("scale", Attribute::Float(s)));
        }
        Ok((
            op.onnx(
                "Attention",
                &[(&q).into(), (&k).into(), (&v).into()],
                &attrs,
            )?,
            Prompt,
        ))
    }
}

impl CausalLMTask {
    /// Encode input_ids and look up an independent auxiliary_ids sequence using
    /// the same table. No vocabulary projection or past/present tensors.
    pub fn build_prompt_features(
        self,
        module: &DenseDecoder,
        limits: Limits,
    ) -> Result<nxrt_ir::Graph> {
        require(
            "prompt features",
            module.is_dense_causal() && !module.position_history,
            "expected a dense causal stack without position history",
        )?;
        let capacity =
            NonZeroUsize::new(self.options.effective_context(module.max_sequence_length))
                .ok_or_else(|| invalid("task context", "effective capacity must be positive"))?;
        let lowered = module.lower(capacity)?;
        let mut graph = GraphBuilder::new(limits);
        let n = graph.symbol("tokens")?;
        let m = graph.symbol("auxiliary_tokens")?;
        let ids = graph.input("input_ids", DataType::Int64, vec![1.into(), n])?;
        let aux = graph.input("auxiliary_ids", DataType::Int64, vec![1.into(), m])?;
        let op = &mut graph.ops();
        let table = crate::models::embedding::TokenEmbedding::new(module.input_embedding.clone())?;
        let (_, positions) = crate::models::decision::prefill_positions(op, &ids, DataType::Int64)?;
        let input = DenseInputs {
            embeddings: table.forward(op, ids)?,
            positions,
            caches: vec![Prompt; module.cache_layers.len()],
            position_history: None,
        };
        let hidden = lowered
            .forward_stack(
                op,
                input,
                Readout::Hidden,
                StackMask::Attention(None),
                None,
                None,
            )?
            .hidden;
        let extra = table.forward(op, aux)?;
        graph.output("hidden_states", &hidden)?;
        graph.output("auxiliary_embeddings", &extra)?;
        graph.finish()
    }
}
