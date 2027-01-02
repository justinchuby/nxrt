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

    pub(super) fn stream_mix(&mut self, op: fixed::streams::Mix) -> Result<()> {
        let g = self.revision.graph();
        let mut bind = |v| bind_value(g, &mut self.builder, &mut self.inputs.values, v);
        let projection = bind(op.projection)?;
        let input = bind(op.input)?;
        let y = crate::drift::stream_writeback::emit_mix(
            &mut self.builder,
            &projection,
            &input,
            tensor(g, op.output)?,
            op.gate_first == 1,
        )?;
        self.inputs.values.insert(op.output, y);
        Ok(())
    }

    pub(super) fn projection_slices(&mut self, op: fixed::streams::Slices) -> Result<()> {
        let graph = self.revision.graph();
        let input = bind_value(graph, &mut self.builder, &mut self.inputs.values, op.input)?;
        let result = crate::drift::stream_writeback::emit_projection_slices(
            &mut self.builder,
            op,
            &input,
            tensor(graph, op.normalized)?,
            tensor(graph, op.gate)?,
        )?;
        self.inputs.values.insert(op.normalized, result[0].clone());
        self.inputs.values.insert(op.gate, result[1].clone());
        Ok(())
    }

    pub(super) fn ngram_gate(&mut self, op: fixed::Ngram, selected: bool) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let g = self.revision.graph();
        let width = op
            .width(g)
            .ok_or_else(|| invalid("invalid conditioned n-gram gate"))?;
        let mut bind = |v| bind_value(g, &mut self.builder, &mut self.inputs.values, v);
        let k = bind(op.keys_raw)?;
        let query = bind(op.query_src)?;
        let values = bind(op.values)?;
        let sk = bind(op.scale_k)?;
        let sq = op.scale_q.map(&mut bind).transpose()?;
        let sc = bind(op.scale_c)?;
        let (raw, y) = if self.plan.subgroup
            && op.supports_group(self.device_info)
            && (selected || enabled!(DriftConditionedNgramGate, api))
        {
            let t = tensor(g, op.norm_out)?;
            let pair = crate::drift::prologue_fusion::emit_conditioned_ngram_gate(
                &mut self.builder,
                &op,
                width,
                &k,
                &sk,
                &query,
                sq.as_ref(),
                &values,
                &sc,
                t,
                t,
            )?;
            committed!(DriftConditionedNgramGate, api);
            pair
        } else {
            let geo = |epsilon| -> Result<_> {
                Ok(fixed::StreamGeometry {
                    tokens: 1,
                    streams: 4,
                    width,
                    norm: crate::layer_normalization::Spec::last_axis_fp32_rms(4, epsilon)
                        .ok_or_else(|| invalid("invalid gate epsilon"))?,
                })
            };
            let keys = self.stream_norm(&geo(op.eps_k)?, &k, &sk, false)?;
            let q = if let Some(s) = sq {
                self.stream_norm(&geo(op.eps_q)?, &query, &s, false)?
            } else {
                query
            };
            let builder = &mut self.builder;
            let product = builder.binary(Binary::Mul, &keys, &q)?;
            let grouped = builder.reshape(&product, [1, 1, 4, width])?;
            let dot = builder.reduce(crate::drift::builder::Reduction::Sum, &grouped, 8)?;
            let scalar = Tensor::new([1; 4], Scalar::F32)?;
            let div = builder.constant(scalar, &op.divisor.to_le_bytes())?;
            let eps = builder.constant(scalar, &op.floor_eps.to_le_bytes())?;
            let scaled = builder.binary(Binary::Div, &dot, &div)?;
            let sign = builder.unary(Unary::Sign, &scaled)?;
            let mag = builder.unary(Unary::Abs, &scaled)?;
            let floor = builder.binary(Binary::Max, &mag, &eps)?;
            let root = builder.unary(Unary::Sqrt, &floor)?;
            let signed = builder.binary(Binary::Mul, &root, &sign)?;
            let gate = builder.unary(Unary::Sigmoid, &signed)?;
            let gate = expand_wire(builder, &gate, [1, 1, 4, width])?;
            let raw = builder.binary(Binary::Mul, &gate, &values)?;
            let raw = builder.reshape(&raw, [1, 1, 1, 4 * width])?;
            let y = self.stream_norm(&geo(op.eps_c)?, &raw, &sc, false)?;
            (raw, y)
        };
        if let Some(v) = op.raw_out {
            self.inputs.values.insert(v, raw);
        }
        self.inputs.values.insert(op.norm_out, y);
        Ok(())
    }
    pub(super) fn residual_rms(&mut self, op: fixed::Residual, selected: bool) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let g = self.revision.graph();
        let geo = op
            .geometry(g)
            .ok_or_else(|| invalid("invalid residual stream normalization"))?;
        let mut bind = |v| bind_value(g, &mut self.builder, &mut self.inputs.values, v);
        let a = bind(op.a)?;
        let b = bind(op.b)?;
        let other = bind(op.other)?;
        let scale = bind(op.scale)?;
        let (sum, y) = if self.plan.subgroup
            && fixed::StreamGeometry::supports_group(self.device_info)
            && (selected || enabled!(DriftResidualAddRms, api))
        {
            let outputs = crate::drift::prologue_fusion::emit_residual_add_rms(
                &mut self.builder,
                geo.width,
                op.epsilon,
                op.other_first != 0,
                &a,
                &b,
                &other,
                &scale,
                tensor(g, op.a)?,
                tensor(g, op.output)?,
            )?;
            committed!(DriftResidualAddRms, api);
            outputs
        } else {
            let inner = self.builder.binary(Binary::Add, &a, &b)?;
            let (l, r) = if op.other_first != 0 {
                (&other, &inner)
            } else {
                (&inner, &other)
            };
            let sum = self.builder.binary(Binary::Add, l, r)?;
            let y = self.stream_norm(&geo, &sum, &scale, false)?;
            (sum, y)
        };
        if let Some(v) = op.sum {
            self.inputs.values.insert(v, sum);
        }
        self.inputs.values.insert(op.output, y);
        Ok(())
    }
    pub(super) fn ngram_hash(&mut self, op: fixed::NgramIndex, selected: bool) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let g = self.revision.graph();
        let past = bind_value(
            g,
            &mut self.builder,
            &mut self.inputs.values,
            op.past_tokens,
        )?;
        let token = bind_value(g, &mut self.builder, &mut self.inputs.values, op.token_ids)?;
        // Indices alone need one dispatch under either policy.
        let fused = op.present_tokens.is_some() && (selected || enabled!(DriftNgramHash, api));
        let (present, indices) = crate::drift::prologue_fusion::emit_ngram_hash(
            &mut self.builder,
            &op,
            fused,
            &past,
            &token,
            tensor(g, op.past_tokens)?,
            tensor(g, op.indices)?,
        )?;
        if fused {
            committed!(DriftNgramHash, api);
        }
        if let Some(id) = op.present_tokens {
            self.inputs
                .values
                .insert(id, present.expect("requested history"));
        }
        self.inputs.values.insert(op.indices, indices);
        Ok(())
    }
    pub(super) fn flat_norm(&mut self, op: fixed::Flat, selected: bool) -> Result<()> {
        let g = self.revision.graph();
        let geo = op
            .geometry(g)
            .ok_or_else(|| invalid("invalid flat stream normalization"))?;
        let input = bind_value(g, &mut self.builder, &mut self.inputs.values, op.input)?;
        let scale = bind_value(g, &mut self.builder, &mut self.inputs.values, op.scale)?;
        let y = self.stream_norm(&geo, &input, &scale, selected)?;
        self.inputs.values.insert(op.output, y);
        Ok(())
    }
    pub(super) fn stream_norm(
        &mut self,
        geo: &fixed::StreamGeometry,
        x: &Value,
        scale: &Value,
        selected: bool,
    ) -> Result<Value> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let fixed::StreamGeometry {
            tokens,
            streams,
            width,
            ref norm,
        } = *geo;
        let flat = [1, 1, tokens, streams * width];
        let scale = self.builder.reshape(scale, [1, 1, streams, width])?;
        let grouped = fixed::StreamGeometry::supports_group(self.device_info);
        if self.plan.subgroup
            && (grouped || (tokens == 1 && crate::drift::builder::supports_x(self.device_info, 32)))
            && (selected || enabled!(DriftFlatStreamRms, api))
        {
            let x = self.builder.reshape(x, flat)?;
            let y = norm.emit_flat_grouped_rms(
                &mut self.builder,
                &x,
                &scale,
                tokens,
                streams,
                width,
                grouped,
            )?;
            committed!(DriftFlatStreamRms, api);
            return Ok(y);
        }
        let grouped = self.builder.reshape(x, [1, tokens, streams, width])?;
        let y = norm.emit_graph_rms(
            &mut self.builder,
            &grouped,
            &scale,
            &[0, 1, 2, 3],
            self.plan.subgroup,
        )?;
        self.builder.reshape(&y, flat)
    }
}
