use super::*;
impl Emitter<'_, '_> {
    pub(super) fn split_projection(&mut self, sg: fixed::Split, selected: bool) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        let spec = sg
            .geometry(graph)
            .ok_or_else(|| invalid("Q8SplitGate requires two equal groups of channels per head"))?;
        let input_shape = logical_shape(graph, sg.activation)?;
        let activation = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            sg.activation,
        )?;
        let weights = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            sg.weights,
        )?;
        let out0 = tensor(graph, sg.out0)?.shape();
        let out1 = tensor(graph, sg.out1)?.shape();
        let (q, gate) = if self.plan.subgroup
            && crate::drift::builder::supports_x(self.device_info, 32)
            && (selected || enabled!(DriftQ8SplitGate, api))
        {
            let pair = crate::packed_matmul::emit_graph_q8_split_gate(
                &mut self.builder,
                &spec.matrix,
                &activation,
                &weights,
                &input_shape,
                spec.groups,
                spec.width,
                out0,
                out1,
                spec.flat,
                sg.sigmoid == 1,
            )?;
            committed!(DriftQ8SplitGate, api);
            pair
        } else {
            let mut projected = input_shape.clone();
            *projected
                .last_mut()
                .ok_or_else(|| invalid("Q8SplitGate requires a channel axis"))? =
                2 * spec.groups * spec.width;
            let raw = crate::packed_matmul::emit_matrix(
                &mut self.builder,
                &spec.matrix,
                &activation,
                &weights,
                &input_shape,
                (DataType::Uint8, &logical_shape(graph, sg.weights)?),
                &projected,
                self.plan.subgroup,
                false,
                None,
                None,
                None,
            )?;
            let (h, c) = (spec.groups as i32, spec.width as i32);
            let grouped = self.builder.reshape(&raw, [1, 1, h, 2 * c])?;
            let q = self.builder.slice(&grouped, [0; 4], [1, 1, h, c], [1; 4])?;
            let mut gate = self
                .builder
                .slice(&grouped, [0, 0, 0, c], [1, 1, h, 2 * c], [1; 4])?;
            if sg.sigmoid == 1 {
                gate = self.builder.unary(Unary::Sigmoid, &gate)?;
            }
            (
                self.builder.reshape(&q, out0)?,
                self.builder.reshape(&gate, out1)?,
            )
        };
        self.inputs.values.insert(sg.out0, q);
        self.inputs.values.insert(sg.out1, gate);
        Ok(())
    }

    pub(super) fn kv_pair(
        &mut self,
        kv: Q8KvPair,
        query: Option<fixed::Split>,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let supported =
            self.plan.subgroup && crate::drift::builder::supports_x(self.device_info, 32);
        if let Some(q) = query
            && !(supported && (selected || enabled!(DriftQkv, api)))
        {
            self.split_projection(q, false)?;
            return self.kv_pair(kv, None, false);
        }
        let g = self.revision.graph();
        let matrix = kv.matrix(g).ok_or_else(|| {
            invalid("Q8ProjectionPair needs matching Q8_0 banks and channel biases")
        })?;
        let mut bind = |v| bind_value(g, &mut self.builder, &mut self.inputs.values, v);
        let x = bind(kv.activation)?;
        let weights = [bind(kv.weights_a)?, bind(kv.weights_b)?];
        let biases = [
            kv.bias_a.map(&mut bind).transpose()?,
            kv.bias_b.map(&mut bind).transpose()?,
        ];
        let input = logical_shape(g, kv.activation)?;
        let output = logical_shape(g, kv.out_a)?;
        let wire = tensor(g, kv.out_a)?.shape();
        let paired =
            query.is_some() || (supported && (selected || enabled!(DriftParallelPacked, api)));
        let fused = std::array::from_fn(|i| {
            biases[i]
                .as_ref()
                .filter(|_| paired && (selected || enabled!(DriftPackedBias, api)))
        });
        let values = if let Some(q) = query {
            let spec = q
                .geometry(g)
                .ok_or_else(|| invalid("Q8 QKV requires grouped query and gate channels"))?;
            let q_weights = bind(q.weights)?;
            let (vq, vg, a, b) = crate::packed_matmul::emit_graph_q8_qkv_gate(
                &mut self.builder,
                &spec.matrix,
                &matrix,
                &x,
                &q_weights,
                &weights[0],
                &weights[1],
                &input,
                spec.groups,
                spec.width,
                tensor(g, q.out0)?.shape(),
                tensor(g, q.out1)?.shape(),
                wire,
                wire,
                spec.flat,
                q.sigmoid == 1,
                fused,
            )?;
            self.inputs.values.insert(q.out0, vq);
            self.inputs.values.insert(q.out1, vg);
            committed!(DriftQkv, api);
            [a, b]
        } else if paired {
            let (a, b) = crate::packed_matmul::emit_graph_q8_kv_pair(
                &mut self.builder,
                &matrix,
                &x,
                &weights[0],
                &weights[1],
                &input,
                wire,
                wire,
                fused,
            )?;
            committed!(DriftParallelPacked, api);
            [a, b]
        } else {
            let shape = logical_shape(g, kv.weights_a)?;
            let mut project = |w| {
                crate::packed_matmul::emit_matrix(
                    &mut self.builder,
                    &matrix,
                    &x,
                    w,
                    &input,
                    (DataType::Uint8, &shape),
                    &output,
                    self.plan.subgroup,
                    false,
                    None,
                    None,
                    None,
                )
            };
            [project(&weights[0])?, project(&weights[1])?]
        };
        for (i, mut value) in values.into_iter().enumerate() {
            if fused[i].is_some() {
                committed!(DriftPackedBias, api);
            } else if let Some(bias) = &biases[i] {
                value = self.builder.binary(Binary::Add, &value, bias)?;
            }
            self.inputs.values.insert([kv.out_a, kv.out_b][i], value);
        }
        Ok(())
    }

    pub(super) fn half_pair(&mut self, op: fixed::Mixed, selected: bool) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let g = self.revision.graph();
        let [q, h] = op
            .matrices(g)
            .ok_or_else(|| invalid("invalid Q8HalfPair geometry"))?;
        let mut bind = |v| bind_value(g, &mut self.builder, &mut self.inputs.values, v);
        let x = bind(op.activation)?;
        let wq = bind(op.weights_a)?;
        let wh = bind(op.weights_b)?;
        let biases = [
            op.bias_a.map(&mut bind).transpose()?,
            op.bias_b.map(&mut bind).transpose()?,
        ];
        let input = logical_shape(g, op.activation)?;
        let paired = self.plan.subgroup
            && crate::drift::builder::supports_x(self.device_info, 32)
            && (selected || enabled!(DriftQ8HalfPair, api));
        let fused = std::array::from_fn(|i| {
            biases[i]
                .as_ref()
                .filter(|_| paired && (selected || enabled!(DriftPackedBias, api)))
        });
        let values = if paired {
            let (a, b) = crate::packed_matmul::emit_graph_q8_half_pair(
                &mut self.builder,
                &q,
                &h,
                &x,
                &wq,
                &wh,
                &input,
                tensor(g, op.out_a)?.shape(),
                tensor(g, op.out_b)?.shape(),
                fused,
            )?;
            committed!(DriftQ8HalfPair, api);
            [a, b]
        } else {
            let mut project = |matrix, w, id, out| {
                crate::packed_matmul::emit_matrix(
                    &mut self.builder,
                    matrix,
                    &x,
                    w,
                    &input,
                    (g.value(id).dtype(), &logical_shape(g, id)?),
                    &logical_shape(g, out)?,
                    self.plan.subgroup,
                    false,
                    None,
                    None,
                    None,
                )
            };
            [
                project(&q, &wq, op.weights_a, op.out_a)?,
                project(&h, &wh, op.weights_b, op.out_b)?,
            ]
        };
        for (i, mut value) in values.into_iter().enumerate() {
            if fused[i].is_some() {
                committed!(DriftPackedBias, api);
            } else if let Some(bias) = &biases[i] {
                value = self.builder.binary(Binary::Add, &value, bias)?;
            }
            self.inputs.values.insert([op.out_a, op.out_b][i], value);
        }
        Ok(())
    }

    pub(super) fn partition(
        &mut self,
        op: fixed::partition::Partition,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let g = self.revision.graph();
        let matrix = op
            .matrix(g)
            .ok_or_else(|| invalid("invalid partitioned Q8 projection"))?;
        let x = bind_value(g, &mut self.builder, &mut self.inputs.values, op.activation)?;
        let w = bind_value(g, &mut self.builder, &mut self.inputs.values, op.weights)?;
        let left = tensor(g, op.left)?;
        let right = tensor(g, op.right)?;
        let (a, b) = if self.plan.subgroup
            && self.device_info.max_buffer_arguments >= 4
            && crate::drift::builder::supports_x(self.device_info, 32)
            && (selected || dispatch!(DriftQ8Partition, api))
        {
            crate::packed_matmul::emit_partition(&mut self.builder, &matrix, &x, &w, left, right)?
        } else {
            let [_, _, rows, cut] = left.shape();
            let columns = cut + right.shape()[3];
            let raw = crate::packed_matmul::emit_matrix(
                &mut self.builder,
                &matrix,
                &x,
                &w,
                &logical_shape(g, op.activation)?,
                (DataType::Uint8, &logical_shape(g, op.weights)?),
                &[1, rows as usize, columns as usize],
                self.plan.subgroup,
                false,
                None,
                None,
                None,
            )?;
            (
                self.builder.slice(&raw, [0; 4], left.shape(), [1; 4])?,
                self.builder
                    .slice(&raw, [0, 0, 0, cut], [1, 1, rows, columns], [1; 4])?,
            )
        };
        self.inputs.values.insert(op.left, a);
        self.inputs.values.insert(op.right, b);
        Ok(())
    }
}
