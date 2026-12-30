use super::*;
impl Emitter<'_, '_> {
    pub(super) fn sample_logits(&mut self, id: NodeId) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        let [Some(logits_id), Some(params_id)] = node.inputs() else {
            return Err(unsupported(
                node,
                "SampleLogits expects logits and params inputs",
            ));
        };
        let [Some(out_id)] = node.outputs() else {
            return Err(unsupported(node, "SampleLogits expects one output"));
        };
        let logits_shape = logical_shape(graph, *logits_id)?;
        let vocab = nxrt_ir::sample_logits::single_row_vocab(&logits_shape)
            .ok_or_else(|| unsupported(node, "SampleLogits requires single-row logits"))?;
        let logits_v = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            *logits_id,
        )?;
        let params_v = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            *params_id,
        )?;
        let out_v = crate::sample_logits::emit_graph(
            &mut self.builder,
            &logits_v,
            &params_v,
            vocab,
            self.plan.subgroup,
        )?;
        self.inputs.values.insert(*out_id, out_v);
        Ok(())
    }

    pub(super) fn projection_slices(&mut self, id: NodeId) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(id);
        let [Some(input)] = node.inputs() else {
            return Err(unsupported(
                node,
                "paired stream projection expects one input",
            ));
        };
        let [Some(normalized), Some(gate)] = node.outputs() else {
            return Err(unsupported(
                node,
                "paired stream projection expects two outputs",
            ));
        };
        let input = bind_value(graph, &mut self.builder, &mut self.inputs.values, *input)?;
        let result = crate::drift::stream_writeback::emit_projection_slices(
            &mut self.builder,
            node,
            &input,
            tensor(graph, *normalized)?,
            tensor(graph, *gate)?,
        )?;
        self.inputs.values.insert(*normalized, result[0].clone());
        self.inputs.values.insert(*gate, result[1].clone());
        Ok(())
    }

    pub(super) fn ngram_gate(
        &mut self,
        spec: crate::drift::prologue_fusion::FusedConditionedNgramGate,
    ) -> Result<()> {
        let graph = self.plan.graph;
        let keys_raw = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.keys_raw,
        )?;
        let scale_k = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.scale_k,
        )?;
        let query_src = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.query_src,
        )?;
        let scale_q = match spec.query_norm {
            Some((sq, _)) => Some(bind_value(
                graph,
                &mut self.builder,
                &mut self.inputs.values,
                sq,
            )?),
            None => None,
        };
        let values_in = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.values,
        )?;
        let scale_c = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.scale_c,
        )?;
        let raw_t = tensor(graph, spec.raw_out)?;
        let norm_t = tensor(graph, spec.norm_out)?;
        let (raw_v, norm_v) = crate::drift::prologue_fusion::emit_conditioned_ngram_gate(
            &mut self.builder,
            &spec,
            &keys_raw,
            &scale_k,
            &query_src,
            scale_q.as_ref(),
            &values_in,
            &scale_c,
            raw_t,
            norm_t,
        )?;
        self.inputs.values.insert(spec.raw_out, raw_v);
        self.inputs.values.insert(spec.norm_out, norm_v);
        Ok(())
    }

    pub(super) fn residual_rms(
        &mut self,
        spec: crate::drift::prologue_fusion::FusedResidualAddRms,
    ) -> Result<()> {
        let graph = self.plan.graph;
        let inner_a = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.inner_a,
        )?;
        let inner_b = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.inner_b,
        )?;
        let outer_other = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.outer_other,
        )?;
        let scale = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.scale,
        )?;
        let sum_t = tensor(graph, spec.sum_out)?;
        let norm_t = tensor(graph, spec.norm_out)?;
        let (sum_v, norm_v) = crate::drift::prologue_fusion::emit_residual_add_rms(
            &mut self.builder,
            &spec,
            &inner_a,
            &inner_b,
            &outer_other,
            &scale,
            sum_t,
            norm_t,
        )?;
        self.inputs.values.insert(spec.sum_out, sum_v);
        self.inputs.values.insert(spec.norm_out, norm_v);
        Ok(())
    }

    pub(super) fn ngram_hash(
        &mut self,
        spec: crate::drift::prologue_fusion::FusedNgramHash,
    ) -> Result<()> {
        let graph = self.plan.graph;
        let past = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.past_tokens,
        )?;
        let toks = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            spec.token_ids,
        )?;
        let pres_t = tensor(graph, spec.present_tokens)?;
        let idx_t = tensor(graph, spec.indices)?;
        let (pres_v, idx_v) = crate::drift::prologue_fusion::emit_ngram_hash(
            &mut self.builder,
            &spec,
            &past,
            &toks,
            pres_t,
            idx_t,
        )?;
        self.inputs.values.insert(spec.present_tokens, pres_v);
        self.inputs.values.insert(spec.indices, idx_v);
        Ok(())
    }

    pub(super) fn flat_norm(&mut self, fusion: FlatStreamRms) -> Result<()> {
        let graph = self.plan.graph;
        let node = graph.node(fusion.norm);
        let rank = logical_shape(graph, node.inputs()[0].unwrap())?.len();
        let spec = crate::layer_normalization::Spec::rms(
            node,
            graph.effective_opset(node).unwrap_or(0),
            rank,
        )
        .expect("matched grouped RMSNormalization");
        let input = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            fusion.input,
        )?;
        let scale = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            fusion.scale,
        )?;
        let result = spec.emit_flat_grouped_rms(
            &mut self.builder,
            &input,
            &scale,
            fusion.tokens,
            fusion.streams,
            fusion.width,
            self.plan.subgroup,
        )?;
        self.inputs.values.insert(fusion.output, result);
        Ok(())
    }
}
