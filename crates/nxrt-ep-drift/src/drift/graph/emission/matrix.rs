use super::*;
impl Emitter<'_, '_> {
    pub(super) fn paired_projection(
        &mut self,
        id: NodeId,
        op: fixed::ProjectionPair,
        selected: bool,
    ) -> Result<()> {
        let graph = self.revision.graph();
        let node = graph.node(id);
        let [wide, gate] = op.ports(graph)?;
        let left = op.x;
        let left = bind_value(graph, &mut self.builder, &mut self.inputs.values, left)?;
        let right = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            wide.weights,
        )?;
        let scalar = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            gate.weights,
        )?;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        if !self.plan.subgroup
            || !crate::drift::builder::supports_x(self.device_info, 32)
            || !(selected || enabled!(DriftOrderedMatMuls, api))
        {
            let right = self.builder.reshape(&right, wide.layout.shape())?;
            let transposed = self.builder.transpose(&right, [0, 1, 3, 2])?;
            let scores = self.builder.matmul(&left, &transposed)?;
            let scalar = self.builder.reshape(&scalar, gate.layout.shape())?;
            let column = self.builder.transpose(&scalar, [0, 1, 3, 2])?;
            let logits = self.builder.matmul(&left, &column)?;
            let probability = self.builder.unary(Unary::Sigmoid, &logits)?;
            self.inputs.values.insert(op.scores, scores);
            self.inputs.values.insert(op.gate, probability);
            return Ok(());
        }
        committed!(DriftOrderedMatMuls, api);
        let flat = self.plan.ordered_weight_layouts.contains_key(&wide.weights);
        let right = if flat {
            right.storage_view()?
        } else {
            self.builder.reshape(&right, wide.layout.shape())?
        };
        let scalar = self.builder.reshape(&scalar, gate.layout.shape())?;
        let output_wire = tensor(graph, wide.output)?;
        let gate_wire = tensor(graph, gate.output)?;
        let columns = output_wire.shape()[3] as u32;
        let source = crate::region::matmul_shader::projection_pair(
            columns,
            flat,
            matches!(gate.rhs, ProjectionRhs::Column),
        );
        // SAFETY: one disjoint subgroup writes each wide slice or the gate.
        let result = unsafe {
            self.builder.shader(
                &source,
                &[
                    (c"x", &left),
                    (c"router_weights", &right),
                    (c"scalar_weights", &scalar),
                ],
                &[(c"out_router", output_wire), (c"out_scalar", gate_wire)],
                Some([32, output_wire.shape()[2] as u32, columns.div_ceil(4) + 1]),
                Some([32, 1, 1]),
            )
        }
        .map_err(|error| unsupported(node, error))?;
        self.inputs.values.insert(wide.output, result[0].clone());
        self.inputs.values.insert(gate.output, result[1].clone());
        Ok(())
    }

    pub(super) fn packed_rhs(
        &mut self,
        id: NodeId,
        pattern: fixed::banks::Scores,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        let node = graph.node(id);
        let output = pattern.output;
        let threads = if pattern.sum_heads == 1 {
            tensor(graph, pattern.left)?.shape()[2] as u32 * 32
        } else {
            32
        };
        if !self.plan.subgroup
            || !crate::drift::builder::supports_x(self.device_info, threads)
            || !(selected || enabled!(DriftPackedRhsMatMul, api))
        {
            return Err(unsupported(
                node,
                "PackedRhsScores requires subgroup dispatch and the packed score kernel. Recompile the standard MatMul graph on this device",
            ));
        }
        let left = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            pattern.left,
        )?;
        let right = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            pattern.right,
        )?;
        let mask = pattern
            .mask
            .map(|entry| {
                bind_value(graph, &mut self.builder, &mut self.inputs.values, entry)
                    .map(|mask| (mask, pattern.scale))
            })
            .transpose()?;
        let result = crate::drift::packed_rhs_matmul::emit(
            &mut self.builder,
            &left,
            &right,
            graph.value(pattern.right).dtype(),
            tensor(graph, output)?,
            pattern.relu == 1,
            pattern.sum_heads == 1,
            mask.as_ref().map(|(mask, scale)| (mask, *scale)),
        )
        .map_err(|error| unsupported(node, error))?;
        if !selected {
            committed!(DriftPackedRhsMatMul, api);
        }
        self.inputs.values.insert(output, result);
        Ok(())
    }

    pub(super) fn direct_mat_mul(
        &mut self,
        id: NodeId,
        op: crate::fused_matmul::TransposedProduct,
        already_selected: bool,
    ) -> Result<()> {
        let graph = self.revision.graph();
        let node = graph.node(id);
        let left = bind_value(graph, &mut self.builder, &mut self.inputs.values, op.left)?;
        let right = bind_value(graph, &mut self.builder, &mut self.inputs.values, op.right)?;
        let output = op.output;
        let target = tensor(graph, output)?;
        let columns = target.shape()[3] as u32;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        enum Product {
            OrderedTiles,
            General,
        }
        let choice = nxrt_ep_api::registry::select_kernel(
            &[Product::OrderedTiles, Product::General],
            |kernel| match kernel {
                Product::OrderedTiles => {
                    self.plan.subgroup
                        && crate::drift::builder::supports_x(self.device_info, 32)
                        && matches!(left.shape(),[1,1,1,k] if k>0 && k<=i32::MAX-128)
                        && matches!(right.shape(),[1,1,n,_] if n>0)
                        && (already_selected || dispatch!(DriftDirectMatMul, api))
                }
                Product::General => true,
            },
        )
        .expect("general product is always registered");
        if matches!(choice.implementation, Product::General) {
            let transposed = self.builder.transpose(&right, [0, 1, 3, 2])?;
            let product = self.builder.matmul(&left, &transposed)?;
            self.inputs.values.insert(output, product);
            return Ok(());
        }
        // SAFETY: each 32-lane group writes one disjoint output slice and
        // the shader bounds both inputs by their matching inner extent.
        let result = unsafe {
            self.builder.shader(
                crate::region::matmul_shader::TRANSPOSED_RHS_ORDERED_TILES,
                &[(c"left", &left), (c"right", &right)],
                &[(c"output", target)],
                Some([32, 1, columns.div_ceil(4)]),
                Some([32, 1, 1]),
            )
        }
        .map_err(|error| unsupported(node, error))?;
        self.inputs.values.insert(output, result[0].clone());
        Ok(())
    }

    pub(super) fn biased_projection(
        &mut self,
        id: NodeId,
        plan: fixed::Rounded,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        let geo=plan.geometry(graph).ok_or_else(||unsupported(graph.node(id),"expected a transposed narrow projection with a channel bias and optional full residual"))?;
        let kernel = half_projection::RoundedKernel::select(
            geo,
            half_projection::projection_scratch(self.device_info),
            || selected || enabled!(DriftHalfBias, api),
        );
        let value = plan.emit(
            graph,
            graph.node(id),
            &mut self.builder,
            &mut self.inputs.values,
            self.plan.subgroup,
            kernel,
        )?;
        if kernel == half_projection::RoundedKernel::Tiled {
            committed!(DriftHalfBias, api);
        }
        self.inputs.values.insert(plan.output, value);
        Ok(())
    }

    pub(super) fn split_gate(
        &mut self,
        id: NodeId,
        gate: math29::split::wire::Spec,
        selected: bool,
    ) -> Result<()> {
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let graph = self.revision.graph();
        if gate.emit(
            graph,
            graph.node(id),
            &mut self.builder,
            &mut self.inputs.values,
            half_projection::projection_scratch(self.device_info),
            || selected || enabled!(DriftSplitGate, api),
        )? {
            committed!(DriftSplitGate, api);
        }
        Ok(())
    }

    pub(super) fn flat_pair(
        &mut self,
        id: NodeId,
        pair: fixed::Dense,
        selected: bool,
    ) -> Result<()> {
        let graph = self.revision.graph();
        let node = graph.node(id);
        let x = bind_value(
            graph,
            &mut self.builder,
            &mut self.inputs.values,
            pair.activation,
        )?;
        let gate = bind_value(graph, &mut self.builder, &mut self.inputs.values, pair.gate)?;
        let up = bind_value(graph, &mut self.builder, &mut self.inputs.values, pair.up)?;
        #[cfg(feature = "fusion-ablation")]
        let api = self.api;
        let implementation = flat_swiglu::Implementation::select(
            self.plan.subgroup,
            crate::drift::builder::supports_x(self.device_info, 32),
            || selected || enabled!(DriftFlatPair, api),
        );
        let out = if implementation == flat_swiglu::Implementation::PairedTiles {
            let flat = pair
                .bank(graph)
                .ok_or_else(|| {
                    unsupported(
                        node,
                        "expected single-row FP32 activation with matching K × N banks",
                    )
                })?
                .shape();
            let gate = self.builder.reshape(&gate, flat)?;
            let up = self.builder.reshape(&up, flat)?;
            let out = flat_swiglu::emit(
                &mut self.builder,
                &x,
                &gate,
                &up,
                tensor(graph, pair.output)?,
            )
            .map_err(|error| unsupported(node, error))?;
            committed!(DriftFlatPair, api);
            out
        } else {
            let gate = self.builder.matmul(&x, &gate)?;
            let up = self.builder.matmul(&x, &up)?;
            let sigmoid = self.builder.unary(Unary::Sigmoid, &gate)?;
            let swish = self.builder.binary(Binary::Mul, &gate, &sigmoid)?;
            self.builder.binary(Binary::Mul, &swish, &up)?
        };
        self.inputs.values.insert(pair.output, out);
        Ok(())
    }
}
