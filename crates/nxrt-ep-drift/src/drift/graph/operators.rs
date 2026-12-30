//! Terminal operator dispatch after compound lowering.
use super::*;
fn transpose_matrix(builder: &mut Builder, x: &Value, shape: &[usize]) -> Result<Value> {
    let [n, k] = shape else {
        return builder.transpose(x, [0, 1, 3, 2]);
    };
    if x.shape()[2] != 1 || *n == 1 {
        return builder.transpose(x, [0, 1, 3, 2]);
    }
    let [1, 1, 1, words] = x.shape() else {
        return Err(invalid("expected a flat matrix port"));
    };
    if *n == 0 || !n.is_multiple_of(4) || *k < 4 || n.checked_mul(*k) != Some(words as usize) {
        return Err(invalid("invalid flat matrix dimensions"));
    }
    let (n, k) = (*n as i32, *k as i32);
    let target = Tensor::new([1, 1, k, n], Scalar::F32)?;
    let source = r#"
MAIN_FUNCTION($0) {
    int i = ucl::GetGlobalId<0>();
    int j = ucl::GetGlobalId<2>();
    int k = args.output.Width();
    if (i >= k || j >= args.output.Slices()) return;
    device const float* p = reinterpret_cast<device const float*>(args.src.GetHandle()) + (4*j)*k + i;
    args.output.Write(float4(p[0], p[k], p[2*k], p[3*k]), i, 0, j, 0);
}
"#;
    // SAFETY: n consists of full four-row groups, n*k fits i32 and the
    // scalar loads only require word alignment. Each lane writes one slice.
    unsafe { builder.shader(source, &[(c"src", x)], &[(c"output", target)], None, None) }
        .map(|mut out| out.pop().expect("weight transpose output"))
}

fn emit_gemm(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    version: u64,
) -> Result<Value> {
    let [a, b, bias @ ..] = inputs else {
        return Err(unsupported(node, "missing Gemm inputs"));
    };
    let shapes = node
        .input_values()
        .map(|id| logical_shape(graph, id))
        .collect::<Result<Vec<_>>>()?;
    let plan = crate::region::Gemm::new(node, version, &shapes)
        .ok_or_else(|| unsupported(node, "invalid Gemm dimensions or bias layout"))?;
    if plan.output != logical_shape(graph, output)? {
        return Err(unsupported(
            node,
            "Gemm output shape differs from declaration",
        ));
    }
    let target = tensor(graph, output)?.shape();
    let options = plan.options;
    let a = builder.reshape(a, plan.inputs[0])?;
    let a = if plan.matrix.axes.trans_a {
        builder.transpose(&a, [0, 1, 3, 2])?
    } else {
        a
    };
    let b = if options.trans_b {
        transpose_matrix(builder, b, &shapes[1])?
    } else {
        b.clone()
    };
    let mut result = builder.matmul(&a, &b)?;
    let scale = |builder: &mut Builder, x: &Value, f: f32| -> Result<Value> {
        if f == 1.0 {
            return Ok(x.clone());
        }
        let c = builder.constant(Tensor::new([1; 4], Scalar::F32)?, &f.to_le_bytes())?;
        builder.binary(Binary::Mul, x, &c)
    };
    result = scale(builder, &result, options.alpha)?;
    if let [c] = bias
        && options.beta != 0.0
    {
        let c = builder.reshape(c, plan.inputs[2])?;
        let c = scale(builder, &c, options.beta)?;
        let product = builder.reshape(&result, plan.result)?;
        result = broadcast_binary(builder, node, Binary::Add, &product, &c)?;
    }
    builder.reshape(&result, target)
}

fn emit_transposed_activation_gemm(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    trans_b: bool,
) -> Result<Value> {
    let ([a, b, bias @ ..], [Some(lhs_id), Some(rhs_id), ..]) = (inputs, node.inputs()) else {
        return Err(unsupported(node, "missing Gemm operands"));
    };
    let first = logical_shape(graph, *lhs_id)?;
    let rhs = logical_shape(graph, *rhs_id)?;
    let out = logical_shape(graph, output)?;
    let geometry = nxrt_ir::gemm::GemmGeometry::new(&first, &rhs, true, trans_b, true)
        .map_err(|e| unsupported(node, e))?;
    geometry
        .validate_output(&first, &rhs, &out)
        .map_err(|e| unsupported(node, e))?;
    let target = tensor(graph, output)?;
    let [batch, height, m, n] = target.shape();
    if rhs.len() != 2
        || a.shape() != [batch, height, geometry.k as i32, m]
        || b.shape()
            != crate::bhwc(&rhs).ok_or_else(|| unsupported(node, "invalid Gemm B layout"))?
    {
        return Err(unsupported(
            node,
            "expected Gemm A as [...,K,M] with a rank-two B",
        ));
    }
    let read = if trans_b {
        "float4 weights = ucl::Init<float4>(0.0f);
             for(int i=0;i<4 && slice*4+i<args.output.Channels();++i) {
               weights[i]=args.rhs.Read(slice*4+i,0,k/4,0)[k%4];
             }"
    } else {
        "float4 weights = args.rhs.Read(k,0,slice,0);"
    };
    // Keep K on the width axis. Read the original RHS orientation and
    // accumulate four output channels without a materialized transpose.
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  int z = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices() || row >= {m} || z >= {batch} * {height}) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int k = 0; k < {k}; ++k) {{
    float value = args.lhs.Read(k, z % {height}, row / 4, z / {height})[row % 4];
    {read}
    result += value * weights;
  }}
  args.output.Write(result, row, z % {height}, slice, z / {height});
}}
"#,
        k = geometry.k
    );
    // SAFETY: geometry checks both matrix axes and all leading extents.
    // The final packed channel slice masks individual transposed reads.
    let product = unsafe {
        builder.shader(
            &source,
            &[(c"lhs", a), (c"rhs", b)],
            &[(c"output", target)],
            Some([
                (n as u32).div_ceil(4),
                m as u32,
                (batch as u32)
                    .checked_mul(height as u32)
                    .filter(|&z| z <= i32::MAX as u32)
                    .ok_or_else(|| unsupported(node, "Gemm batch exceeds grid capacity"))?,
            ]),
            None,
        )
    }?;
    if let [c] = bias {
        nxrt_ir::gemm::validate_bias(
            &logical_shape(
                graph,
                node.inputs()
                    .get(2)
                    .copied()
                    .flatten()
                    .ok_or_else(|| unsupported(node, "missing Gemm bias"))?,
            )?,
            &out,
        )
        .map_err(|e| unsupported(node, e))?;
        return broadcast_binary(builder, node, Binary::Add, &product[0], c);
    }
    Ok(product[0].clone())
}

pub(super) fn emit(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    subgroup: bool,
    projection_view: Option<[i32; 3]>,
) -> Result<Value> {
    if is_drift_op(node, crate::drift::visibility::OP) {
        let ([indices], [Some(index_id)]) = (inputs, node.inputs()) else {
            return Err(unsupported(node, "index visibility requires one tensor"));
        };
        if graph.value(*index_id).dtype() != DataType::Int64
            || graph.value(output).dtype() != DataType::Bool
        {
            return Err(unsupported(
                node,
                "index visibility requires INT64 indices and BOOL output",
            ));
        }
        return crate::drift::visibility::emit(builder, indices, tensor(graph, output)?)
            .map_err(|error| unsupported(node, error));
    }
    if node.domain() == nxrt_ir::RUNTIME_DOMAIN
        && node.op_type == nxrt_optimizer::rank_histogram::OP
        && node.version == Some(1)
    {
        let ([counts, ranks], [Some(c), Some(r)]) = (inputs, node.inputs()) else {
            return Err(unsupported(node, "rank lookup requires counts and ranks"));
        };
        return crate::drift::rank_lookup::emit(
            builder,
            counts,
            ranks,
            &logical_shape(graph, *c)?,
            &logical_shape(graph, *r)?,
            tensor(graph, output)?,
        )
        .map_err(|error| unsupported(node, error));
    }
    if is_drift_op(node, crate::drift::stream_writeback::MIX_OP) {
        let [projection, input] = inputs else {
            return Err(unsupported(
                node,
                "stream mix requires a projection and input",
            ));
        };
        let Some(order @ (0 | 1)) = node.attr("gate_first").and_then(|value| value.as_int()) else {
            return Err(unsupported(
                node,
                "stream mix requires the original multiply order",
            ));
        };
        if node
            .input_values()
            .chain([output])
            .any(|id| graph.value(id).dtype() != DataType::Float32)
        {
            return Err(unsupported(node, "stream mix requires FP32 tensors"));
        }
        let gate_first = order == 1;
        return crate::drift::stream_writeback::emit_mix(
            builder,
            projection,
            input,
            tensor(graph, output)?,
            gate_first,
        );
    }
    if is_drift_op(node, crate::drift::stream_writeback::OP) {
        let (original, block, gates, second_block) = match inputs {
            [original, block, gates] => (original, block, gates, None),
            [original, block, gates, second] => (original, block, gates, Some(second)),
            _ => {
                return Err(unsupported(
                    node,
                    "stream writeback requires three or four inputs",
                ));
            }
        };
        let expected = tensor(graph, output)?;
        let order = node
            .attr("order")
            .and_then(|value| value.as_int())
            .ok_or_else(|| {
                unsupported(node, "stream writeback requires the original operand order")
            })?;
        let [batch, height, width, channels] = expected.shape();
        if channels % 16 != 0
            || original.shape() != expected.shape()
            || block.shape() != [batch, height, width, channels / 4]
            || gates.shape() != [batch, height, width, 4]
            || second_block.is_some_and(|value| value.shape() != block.shape())
            || node
                .input_values()
                .chain([output])
                .any(|id| graph.value(id).dtype() != DataType::Float32)
        {
            return Err(unsupported(
                node,
                "stream writeback requires matching FP32 leading coordinates and four aligned streams",
            ));
        }
        return crate::drift::stream_writeback::emit(
            builder,
            original,
            block,
            gates,
            second_block,
            expected,
            order,
            None,
        );
    }
    if half_projection::is_product(graph, node) {
        let projection = half_projection::Projection::parse(graph, node).ok_or_else(|| {
            unsupported(node, "expected matching FP16 or BF16 projections with rank-two weights and optional channel bias")
        })?;
        return projection.emit(graph, node, builder, inputs, output, subgroup);
    }
    if crate::packed_matmul::accepts_graph(node) {
        let ([activation, weights], [Some(x), Some(w)]) = (inputs, node.inputs()) else {
            return Err(unsupported(
                node,
                "packed projection requires an activation and a weight",
            ));
        };
        if graph.value(*x).dtype() != DataType::Float32
            || !matches!(
                graph.value(*w).dtype(),
                DataType::Uint8 | DataType::BFloat16 | DataType::Float16
            )
            || graph.value(output).dtype() != DataType::Float32
        {
            return Err(unsupported(
                node,
                "packed projection requires FP32 activation and output and quantized or half weights",
            ));
        }
        return crate::packed_matmul::emit_graph(
            builder,
            node,
            activation,
            weights,
            &logical_shape(graph, *x)?,
            (graph.value(*w).dtype(), &logical_shape(graph, *w)?),
            &logical_shape(graph, output)?,
            subgroup,
            widened_from(graph, *x, graph.value(*w).dtype()),
            projection_view,
        );
    }
    if let Some(spec) = crate::layer_normalization::Spec::packed_group(graph, node) {
        return spec.emit_packed_group(
            graph,
            node,
            builder,
            inputs,
            tensor(graph, output)?,
            subgroup,
        );
    }
    let version = graph
        .effective_opset(node)
        .filter(|_| {
            node.is_default_domain() && node.overload.is_empty() && !node.has_runtime_artifact()
        })
        .ok_or_else(|| unsupported(node, "requires a standard ONNX operator"))?;
    if let Some((alpha, ty)) = packed_swish(graph, node, version) {
        let [x] = inputs else {
            return Err(unsupported(node, "Swish requires one operand"));
        };
        let target = tensor(graph, output)?;
        if x.shape() != target.shape() {
            return Err(unsupported(node, "Swish requires matching packed shapes"));
        }
        let (grid, source) =
            crate::elementary_contrib::packed_swish_source(x.shape()[3], ty, alpha.to_bits());
        // SAFETY: The flat grid bounds-checks each four-word slice and
        // reads and writes the same index in identically sized buffers.
        let values = unsafe {
            builder.shader(
                &source,
                &[(c"src", x)],
                &[(c"output", target)],
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        return Ok(values[0].clone());
    }
    if let Some(epsilon) = half_layer::epsilon(graph, node) {
        return half_layer::emit(graph, node, inputs, builder, subgroup, epsilon);
    }
    if node.op_type == "RMSNormalization"
        && let Some(epsilon) = half_rms::epsilon(graph, node)
    {
        return half_rms::emit(graph, node, inputs, builder, subgroup, epsilon);
    }
    if let Some(op) = math29::parse(graph, node, version) {
        return math29::emit(graph, builder, node, inputs, output, op);
    }
    if let Some(target) = crate::cast::cast_target(node, version)
        && let ([input], [Some(source)]) = (inputs, node.inputs())
    {
        let shape = logical_shape(graph, *source)?;
        if target != graph.value(output).dtype() || shape != logical_shape(graph, output)? {
            return Err(unsupported(
                node,
                "Cast type or shape differs from the declaration",
            ));
        }
        let dtype = graph.value(*source).dtype();
        if dtype == target {
            return Ok(input.clone());
        }
        if dtype == DataType::Bool && matches!(target, DataType::Float32 | DataType::Int64) {
            let count = nxrt_ir::checked_numel(&shape)
                .ok_or_else(|| unsupported(node, "Cast element count overflows"))?;
            return crate::cast::emit_graph_bool(
                builder,
                input,
                target,
                tensor(graph, output)?,
                count,
            )
            .map_err(|error| unsupported(node, error));
        }
        if let (
            DataType::Float32,
            narrow @ (DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN),
        )
        | (
            narrow @ (DataType::Float16 | DataType::BFloat16 | DataType::Float8E4M3FN),
            DataType::Float32,
        ) = (dtype, target)
        {
            let count = nxrt_ir::checked_numel(&shape)
                .ok_or_else(|| unsupported(node, "Cast element count overflows"))?;
            return crate::cast::emit_graph_packed_float(
                builder,
                input,
                narrow,
                tensor(graph, output)?,
                count,
                target == DataType::Float32,
            )
            .map_err(|error| unsupported(node, error));
        }
        if matches!(
            (dtype, target),
            (DataType::Int64, DataType::Float32 | DataType::Bool)
                | (DataType::Float32, DataType::Bool | DataType::Int64)
        ) {
            let count = nxrt_ir::checked_numel(&shape)
                .ok_or_else(|| unsupported(node, "Cast element count overflows"))?;
            return crate::cast::emit_graph_word_cast(
                builder,
                dtype,
                target,
                input,
                tensor(graph, output)?,
                count,
            )
            .map_err(|error| unsupported(node, error));
        }
        return Err(unsupported(
            node,
            format!("Cast from {dtype:?} to {target:?} is unavailable"),
        ));
    }
    if is_static_view(node) {
        let [input] = inputs else {
            return Err(unsupported(node, "expected one data operand"));
        };
        return emit_view(graph, builder, node, input, output, version);
    }
    if crate::einsum::vector_outer_product(graph, node, version) {
        let [a, b] = inputs else {
            return Err(unsupported(
                node,
                "Einsum outer product requires two vectors",
            ));
        };
        let target = tensor(graph, output)?.shape();
        let [1, 1, m, n] = target else {
            return Err(unsupported(
                node,
                "Einsum outer product requires a matrix result",
            ));
        };
        let col = builder.reshape(a, [1, 1, m, 1])?;
        let row = builder.reshape(b, [1, 1, 1, n])?;
        return builder.matmul(&col, &row);
    }
    if let Some(spec) = graph_reduction(graph, node) {
        let ([input], Some(data)) = (inputs, node.input_values().next()) else {
            return Err(unsupported(node, "expected one data operand for reduction"));
        };
        let dtype = graph.value(data).dtype();
        if spec.graph_scan(dtype) {
            let shape = logical_shape(graph, data)?;
            if graph.value(output).dtype() != dtype || shape != logical_shape(graph, output)? {
                return Err(unsupported(
                    node,
                    "whole-graph scan needs matching input and output shapes and dtypes",
                ));
            }
            let axis = constant_i64_tensor(graph, node, 1, 0)?[0];
            return spec
                .emit_graph_scan(builder, input, &shape, dtype, axis)
                .map_err(|error| unsupported(node, error));
        }
        if graph.value(output).dtype() != dtype
            || !(dtype == DataType::Float32
                || (dtype == DataType::Int64 && spec.graph_int64_extreme()))
        {
            return Err(unsupported(
                node,
                "whole-graph reduction requires FP32 data or INT64 extrema",
            ));
        }
        let axes = match node.inputs().get(1).copied().flatten() {
            Some(_) => Some(constant_i64(graph, node, 1)?),
            None => None,
        };
        let shape = logical_shape(graph, data)?;
        let (mask, reduced_shape, collapsed) = spec
            .graph_axes_collapsed(&shape, axes.as_deref())
            .map_err(|error| unsupported(node, error))?;
        if reduced_shape != logical_shape(graph, output)? {
            return Err(unsupported(
                node,
                "reduction result disagrees with the declared shape",
            ));
        }
        let result = if mask == 0 {
            if spec.graph_sum_square() && shape.is_empty() {
                builder.binary(Binary::Mul, input, input)?
            } else if spec.graph_l2()
                && dtype == DataType::Float32
                && !(shape.is_empty() && spec.is_noop_empty_axes())
                && !(axes.as_deref().is_some_and(|a| a.is_empty()) && spec.is_noop_empty_axes())
            {
                // Scalar ReduceL2 (or empty-axes ReduceL2 with noop_with_empty_axes=0)
                // still computes sqrt(x^2) = |x|, never returning negative values unchanged.
                if shape.is_empty() {
                    builder.unary(Unary::Abs, input)?
                } else {
                    input.clone()
                }
            } else {
                input.clone()
            }
        } else if dtype == DataType::Int64 {
            if shape.len() > 4 {
                return Err(unsupported(
                    node,
                    "INT64 reduction requires a rank-four logical shape",
                ));
            }
            spec.emit_graph_int64(builder, input, &shape, &reduced_shape, mask)
                .map_err(|error| unsupported(node, error))?
        } else {
            let collapsed_wire = crate::bhwc(&collapsed).ok_or_else(|| {
                unsupported(node, "collapsed reduction shape exceeds BHWC limits")
            })?;
            let prepared = if input.shape() == collapsed_wire {
                input.clone()
            } else {
                builder.reshape(input, collapsed_wire)?
            };
            if spec.graph_sum_square() {
                let square = builder.binary(Binary::Mul, &prepared, &prepared)?;
                builder.reduce(crate::drift::builder::Reduction::Sum, &square, mask)?
            } else if spec.graph_l2() {
                emit_graph_reduce_l2(builder, &prepared, mask)?
            } else {
                builder.reduce(
                    spec.graph_primitive().expect("admitted primitive"),
                    &prepared,
                    mask,
                )?
            }
        };
        let expected = tensor(graph, output)?.shape();
        return if result.shape() == expected {
            Ok(result)
        } else {
            builder.reshape(&result, expected)
        };
    }
    if node.op_type == "Concat" && version >= 4 && node.attributes.len() == 1 {
        let dtype = graph.value(output).dtype();
        if !matches!(
            dtype,
            DataType::Float32
                | DataType::Float16
                | DataType::BFloat16
                | DataType::Int64
                | DataType::Bool
        ) || node
            .input_values()
            .any(|id| graph.value(id).dtype() != dtype)
        {
            return Err(unsupported(
                node,
                "Concat requires a common FP32, FP16, BF16, INT64, or BOOL type",
            ));
        }
        let shapes = node
            .input_values()
            .map(|id| logical_shape(graph, id))
            .collect::<Result<Vec<_>>>()?;
        let (axis, shape) = node
            .attr("axis")
            .and_then(|attr| attr.as_int())
            .and_then(|axis| crate::concat::output_shape(axis, &shapes))
            .ok_or_else(|| unsupported(node, "Concat axis or operand shapes are invalid"))?;
        if shape != logical_shape(graph, output)? {
            return Err(unsupported(
                node,
                "Concat result differs from the declared shape",
            ));
        }
        if matches!(dtype, DataType::Float16 | DataType::BFloat16) {
            return half_layout::concat(
                builder,
                inputs,
                &shapes,
                axis,
                &shape,
                tensor(graph, output)?,
            );
        }
        if shape.len() <= 4 {
            return builder.concat(inputs, 4 - shape.len() + axis);
        }
        let axes = retained_axes(&shape);
        if dtype != DataType::Float32 {
            return Err(unsupported(node, "rank above four requires FP32 Concat"));
        }
        if inputs.len() == 1 {
            return Ok(inputs[0].clone());
        }
        let slot = axes
            .iter()
            .position(|&candidate| candidate == axis)
            .ok_or_else(|| unsupported(node, "Concat axis is absent from the output layout"))?;
        let operands = inputs
            .iter()
            .zip(&shapes)
            .map(|(value, input)| {
                let wire = aligned_wire(input, &shape)
                    .ok_or_else(|| unsupported(node, "Concat exceeds BHWC limits"))?;
                builder.reshape(value, wire)
            })
            .collect::<Result<Vec<_>>>()?;
        return builder.concat(&operands, 4 - axes.len() + slot);
    }
    if let Some(op) = crate::SelectOp::for_node(node, version)
        && let Some(result) = emit_selection(graph, builder, node, op, inputs, output)?
    {
        return Ok(result);
    }
    if graph.value(output).dtype() == DataType::Int64
        && let Some(code) = crate::bitwise::word_arithmetic(node, version)
            .and_then(|op| op.paired_opcode(DataType::Int64))
            .or_else(|| {
                matches!(node.op_type.as_str(), "BitwiseXor" | "Mod")
                    .then(|| crate::bitwise::Bitwise::opcode(node, version))
                    .flatten()
            })
    {
        let ([left, right], [Some(a), Some(b)]) = (inputs, node.inputs()) else {
            return Err(unsupported(node, "INT64 arithmetic needs two input values"));
        };
        if [*a, *b]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Int64)
        {
            return Err(unsupported(node, "INT64 arithmetic needs INT64 operands"));
        }
        let shape =
            nxrt_ir::broadcast_shapes(&logical_shape(graph, *a)?, &logical_shape(graph, *b)?)
                .map_err(|error| unsupported(node, error))?;
        if shape != logical_shape(graph, output)? {
            return Err(unsupported(
                node,
                "INT64 broadcast result differs from the declared shape",
            ));
        }
        let tensor = tensor(graph, output)?;
        let left = expand_wire(builder, left, tensor.shape())?;
        let right = expand_wire(builder, right, tensor.shape())?;
        let source = crate::select_shader::int64_arithmetic_source(code)?;
        // SAFETY: the shared signed-word shader reads paired INT64 words in
        // operands expanded to the exact validated output geometry.
        let result = unsafe {
            builder.shader(
                &source,
                &[(c"left", &left), (c"right", &right)],
                &[(c"output", tensor)],
                None,
                None,
            )
        }?;
        return Ok(result[0].clone());
    }
    let dtype = graph.value(output).dtype();
    if let Some((code, _)) = crate::elementwise::narrow_binary_ports(node, graph, version) {
        let ([left, right], [Some(a), Some(b)]) = (inputs, node.inputs()) else {
            return Err(unsupported(node, "packed arithmetic requires two inputs"));
        };
        let geometry =
            NarrowBinaryGeometry::checked(&logical_shape(graph, *a)?, &logical_shape(graph, *b)?)
                .map_err(|error| unsupported(node, error))?;
        let NarrowBinaryGeometry::Dense(geometry) = geometry else {
            return Err(unsupported(
                node,
                "empty packed arithmetic requires per-node dispatch",
            ));
        };
        if geometry.output != logical_shape(graph, output)? {
            return Err(unsupported(
                node,
                "packed arithmetic broadcast result differs from the declared shape",
            ));
        }
        let format = crate::elementwise::narrow_format(dtype)
            .ok_or_else(|| unsupported(node, "expected FP16 or BF16 arithmetic"))?;
        let (grid, code) =
            crate::region::word_cast_shader::packed_binary(&geometry, format, subgroup, code)?;
        let words = |dims: [i32; 4]| [1, 1, 1, (dims.iter().product::<i32>() + 1) / 2];
        if left.shape() != words(geometry.left) || right.shape() != words(geometry.right) {
            return Err(unsupported(
                node,
                "expected densely packed arithmetic operands",
            ));
        }
        // SAFETY: The checked broadcast maps every logical output to a valid
        // element in each flat input. The shader zeroes unused word lanes.
        let values = unsafe {
            builder.shader(
                &code,
                &[(c"left", left), (c"right", right)],
                &[(c"output", tensor(graph, output)?)],
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        return Ok(values[0].clone());
    }
    if node.op_type == "Transpose"
        && node
            .input_values()
            .any(|id| is_flat_packed_float(graph.value(id).dtype()))
    {
        return half_layout::transpose(graph, node, builder, inputs, output);
    }
    let first = logical_shape(
        graph,
        node.input_values()
            .next()
            .ok_or_else(|| unsupported(node, "no operands"))?,
    )?;
    if let Some(spec) = graph_dft(graph, node)
        && let [x] = inputs
        && dtype == DataType::Float32
        && node
            .input_values()
            .next()
            .is_some_and(|id| graph.value(id).dtype() == dtype)
    {
        let scalar = |i: usize| {
            node.inputs()
                .get(i)
                .copied()
                .flatten()
                .map(|_| constant_i64_tensor(graph, node, i, 0).map(|v| v[0]))
                .transpose()
        };
        let value = spec.emit_graph(
            builder,
            x,
            &first,
            scalar(1)?,
            scalar(2)?,
            &logical_shape(graph, output)?,
        )?;
        return builder.reshape(&value, tensor(graph, output)?.shape());
    }
    if crate::region::Activation::piecewise_code(node, version).is_some() {
        let shapes = node
            .input_values()
            .map(|id| logical_shape(graph, id))
            .collect::<Result<Vec<_>>>()?;
        if dtype != DataType::Float32
            || first != logical_shape(graph, output)?
            || node
                .input_values()
                .any(|id| graph.value(id).dtype() != dtype)
        {
            return Err(unsupported(
                node,
                "piecewise activation requires shape-preserving FP32",
            ));
        }
        return crate::region::Activation::new(node, version, &shapes)
            .ok_or_else(|| unsupported(node, "invalid activation signature or parameters"))?
            .emit_piecewise(builder, inputs);
    }
    if node.op_type == "Clip" {
        let shapes = node
            .input_values()
            .map(|id| logical_shape(graph, id))
            .collect::<Result<Vec<_>>>()?;
        let spec = crate::region::Clip::new_graph(node, version, &shapes)
            .ok_or_else(|| unsupported(node, "invalid Clip signature or nonscalar bounds"))?;
        if first != logical_shape(graph, output)? {
            return Err(unsupported(node, "Clip must preserve its input shape"));
        }
        if node
            .input_values()
            .any(|id| graph.value(id).dtype() != dtype)
        {
            return Err(unsupported(
                node,
                "Clip bounds and data must have the output dtype",
            ));
        }
        if dtype == DataType::Int64 && version >= 12 {
            let min = node.inputs().get(1).is_some_and(Option::is_some);
            let max = node.inputs().get(2).is_some_and(Option::is_some);
            let names = [
                Some(c"src"),
                min.then_some(c"lower"),
                max.then_some(c"upper"),
            ];
            let bindings: Vec<_> = names.into_iter().flatten().zip(inputs).collect();
            let source = crate::select_shader::int64_clip_source(min, max);
            let output_tensor = tensor(graph, output)?;
            // SAFETY: Clip::new_graph validates scalar bounds. Each dispatch
            // reads and writes the same paired-word slice of the data tensor.
            let values = unsafe {
                builder.shader(
                    &source,
                    &bindings,
                    &[(c"output", output_tensor)],
                    None,
                    None,
                )
            }?;
            return Ok(values[0].clone());
        }
        if dtype != DataType::Float32 {
            return Err(unsupported(
                node,
                "Clip requires FP32 or opset 12+ INT64 values",
            ));
        }
        return spec
            .emit_graph(builder, inputs)
            .map_err(|error| unsupported(node, error));
    }
    if packed_convolution(graph, node) {
        return emit_spatial_conv(graph, builder, node, inputs, output, subgroup, None);
    }
    if is_graph_resize(graph, node) {
        let [x] = inputs else {
            return Err(unsupported(node, "Resize expects one data operand"));
        };
        return emit_graph_resize(graph, builder, node, x, output);
    }
    let index_transpose = node.op_type == "Transpose" && dtype == DataType::Int64;
    if (dtype != DataType::Float32 && !index_transpose)
        || node
            .input_values()
            .any(|id| graph.value(id).dtype() != dtype)
    {
        return Err(unsupported(node, "this operator requires FP32 tensors"));
    }
    if crate::rotary::Rotary::accepts_graph_node(node, version) {
        let mut shapes = Vec::with_capacity(node.inputs().len());
        let mut dtypes = Vec::with_capacity(node.inputs().len());
        for slot in node.inputs() {
            if let Some(id) = slot {
                shapes.push(logical_shape(graph, *id)?);
                dtypes.push(graph.value(*id).dtype());
            } else {
                shapes.push(Vec::new());
                dtypes.push(DataType::Float32);
            }
        }
        return crate::rotary::Rotary::emit_graph(builder, node, version, inputs, &shapes, &dtypes)
            .map_err(|error| unsupported(node, error));
    }
    if crate::dropout::Dropout::legacy_identity(node, version)
        && let [x] = inputs
        && first == logical_shape(graph, output)?
    {
        return Ok(x.clone());
    }
    if node.op_type == "BatchNormalization"
        && let [x, scale, bias, mean, var] = inputs
    {
        let shapes = node
            .input_values()
            .map(|id| logical_shape(graph, id))
            .collect::<Result<Vec<_>>>()?;
        let spec = crate::region::Normalization::new(node, version, &shapes)
            .filter(|_| logical_shape(graph, output).is_ok_and(|out| out == first))
            .ok_or_else(|| {
                unsupported(
                    node,
                    "expected inference BatchNormalization with per-channel statistics",
                )
            })?;
        if builder.supports_shader()
            && inputs
                .iter()
                .zip(&shapes)
                .all(|(value, shape)| Some(value.shape()) == crate::bhwc(shape))
            && let Some(shader) = spec.batch_shader()
        {
            let names = crate::region::Normalization::BATCH_PORTS;
            let ports: [_; 5] = std::array::from_fn(|i| (names[i], &inputs[i]));
            // SAFETY: input and output shapes coincide, and all four parameters
            // are packed vectors with exactly one scalar per logical channel.
            return unsafe {
                builder.shader(
                    &shader,
                    &ports,
                    &[(c"output", tensor(graph, output)?)],
                    None,
                    None,
                )
            }
            .map(|mut values| values.pop().expect("batch normalization output"));
        }
        let (channels, epsilon) = spec
            .batch_parameters()
            .ok_or_else(|| unsupported(node, "expected inference BatchNormalization"))?;
        let mean = builder.reshape(mean, channels)?;
        let var = builder.reshape(var, channels)?;
        let scale = builder.reshape(scale, channels)?;
        let bias = builder.reshape(bias, channels)?;
        let eps = builder.constant(Tensor::new([1; 4], Scalar::F32)?, &epsilon.to_le_bytes())?;
        let stable = builder.binary(Binary::Add, &var, &eps)?;
        let std = builder.unary(Unary::Sqrt, &stable)?;
        let centered = builder.binary(Binary::Sub, x, &mean)?;
        let norm = builder.binary(Binary::Div, &centered, &std)?;
        let scaled = builder.binary(Binary::Mul, &norm, &scale)?;
        return builder.binary(Binary::Add, &scaled, &bias);
    }
    if node.op_type == "Gemm" && dtype == DataType::Float32 {
        // The direct shader is a layout optimization. All other projections
        // can use ordinary graph operations without leaving the device.
        if (2..=4).contains(&first.len())
            && let Some((true, trans_b)) = nxrt_ir::gemm::unscaled_transposes(graph, node)
        {
            return emit_transposed_activation_gemm(graph, builder, node, inputs, output, trans_b);
        }
        return emit_gemm(graph, builder, node, inputs, output, version);
    }
    if is_window_pool(node, version) {
        let ([input], [Some(data)]) = (inputs, node.inputs()) else {
            return Err(unsupported(node, "expected one pool input"));
        };
        if dtype != DataType::Float32 || graph.value(*data).dtype() != dtype {
            return Err(unsupported(node, "window pooling needs FP32"));
        }
        let target = tensor(graph, output)?;
        let source = crate::region::WindowPool::new(node, version, &[logical_shape(graph, *data)?])
            .and_then(|spec| spec.graph_source(input.shape(), target.shape()))
            .ok_or_else(|| unsupported(node, "invalid window geometry"))?;
        // SAFETY: the shared pool shader bounds every read and write using the
        // verified NCHW descriptors and the same geometry as the standalone kernel.
        let result = unsafe {
            builder.shader(
                &source,
                &[(c"src", input)],
                &[(c"output", target)],
                None,
                None,
            )
        }?;
        return Ok(result[0].clone());
    }
    if is_graph_conv_or_transpose(graph, node) {
        return emit_graph_conv_or_transpose(graph, builder, node, inputs, output, subgroup);
    }
    let rank = first.len();
    let kept = retained_axes(&first);
    let axis = |raw: i64| {
        if kept.len() > 4 {
            return None;
        }
        let rank = rank as i64;
        let normalized = if raw < 0 { raw + rank } else { raw };
        kept.iter()
            .position(|&axis| axis as i64 == normalized)
            .map(|slot| 4 - kept.len() + slot)
    };
    let attributes = &node.attributes;
    let glu = nxrt_ir::standard_math::gated(node, version);
    if glu.is_some() {
        let [gate, up] = inputs else {
            return Err(unsupported(node, "GLU requires gate and up inputs"));
        };
        let shape = logical_shape(graph, output)?;
        if gate.shape() != up.shape()
            || node
                .input_values()
                .any(|id| logical_shape(graph, id).ok().as_ref() != Some(&shape))
        {
            return Err(unsupported(
                node,
                "GLU requires identical input and output shapes",
            ));
        }
    }
    let value = match (node.op_type.as_str(), inputs) {
        ("MatMul", [a, b]) if rank > 4 && attributes.is_empty() && version >= 1 => {
            let [left, right] = folded_product(graph, node)
                .ok_or_else(|| unsupported(node, "incompatible batched MatMul axes"))?;
            let a = builder.reshape(a, left)?;
            let b = builder.reshape(b, right)?;
            let product = builder.matmul(&a, &b)?;
            builder.reshape(&product, tensor(graph, output)?.shape())
        }
        ("MatMul", [a, b])
            if attributes.is_empty()
                && graph_float_matmul_fits_primitive(graph, node)
                && (2..=4).contains(&rank)
                && version >= 1
                && (2..=4).contains(
                    &logical_shape(graph, node.input_values().nth(1).unwrap())?.len(),
                ) =>
        {
            let a_sh = a.shape();
            let b_sh = b.shape();
            if subgroup
                && a_sh[..3] == [1, 1, 1]
                && b_sh[..2] == [1, 1]
                && a_sh[3] == b_sh[2]
                && a_sh[3] % 64 == 0
                && b_sh[3] % 128 == 0
                && let Some(words) = b_sh[2].checked_mul(b_sh[3])
                && b.storage_view()?.shape() == [1, 1, 1, words]
            {
                flat_projection(builder, a, &b.storage_view()?, tensor(graph, output)?)
            } else if a_sh[0] != 1 && a_sh[..2] == b_sh[..2] {
                let batch = a_sh[0]
                    .checked_mul(a_sh[1])
                    .ok_or_else(|| unsupported(node, "matmul batch count overflow"))?;
                let left = builder.reshape(a, [1, batch, a_sh[2], a_sh[3]])?;
                let right = builder.reshape(b, [1, batch, b_sh[2], b_sh[3]])?;
                let product = builder.matmul(&left, &right)?;
                builder.reshape(&product, tensor(graph, output)?.shape())
            } else if a_sh[0] != 1 && b_sh[0] == 1 && b_sh[1] == 1 {
                let rows = a_sh[0]
                    .checked_mul(a_sh[1])
                    .and_then(|n| n.checked_mul(a_sh[2]))
                    .ok_or_else(|| unsupported(node, "matmul row count overflow"))?;
                let lhs = builder.reshape(a, [1, 1, rows, a_sh[3]])?;
                let product = builder.matmul(&lhs, b)?;
                builder.reshape(&product, tensor(graph, output)?.shape())
            } else if a_sh[0] == 1
                && a_sh[1] == 1
                && b_sh[0] == 1
                && b_sh[1] == 1
                && a_sh[3] == b_sh[2]
                && a_sh[2] >= 32
                && a_sh[3] >= 64
                && a_sh[3] % 32 == 0
                && b_sh[3] >= 32
                && b_sh[3] % 4 == 0
                && node
                    .input_values()
                    .all(|id| widened_from(graph, id, DataType::Float16))
                && builder.supports_tensor_ops()?
                && builder.supports_x_workgroup(128)?
            {
                let rows = a_sh[2] as usize;
                let k = a_sh[3] as usize;
                let cols = b_sh[3] as usize;
                let blocks = k / 32;
                let source = format!(
                    r#"
MAIN_FUNCTION($0) {{
  threadgroup float slab[1024];
  threadgroup half* As = reinterpret_cast<threadgroup half*>(slab);
  threadgroup half* Bs = As + 32 * 32;
  int local = ucl::GetLocalId<0>();
  int row0 = ucl::GetGroupId<1>() * 32;
  int col0 = ucl::GetGroupId<2>() * 32;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_k = local >> 2;
  int b_vec = local & 3;
  int r_in = row0 + a_row;
  int slice0 = col0 >> 2;
  int b_slices = args.b.Slices();
  auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 32));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 32));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) c0[i] = 0.0f;
  }}
  int ao = a_row * 32 + a_vec * 8;
  int bo = b_k * 32 + b_vec * 8;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    *reinterpret_cast<threadgroup half4*>(As + ao) = half4((r_in < {rows}) ? args.a.Read(r_in, 0, k_slice) : float4(0.0f));
    *reinterpret_cast<threadgroup half4*>(As + ao + 4) = half4((r_in < {rows}) ? args.a.Read(r_in, 0, k_slice + 1) : float4(0.0f));
    int k_row = block * 32 + b_k;
    int cs0 = slice0 + b_vec * 2;
    int cs1 = cs0 + 1;
    *reinterpret_cast<threadgroup half4*>(Bs + bo) = half4((cs0 < b_slices) ? args.b.Read(k_row, 0, cs0) : float4(0.0f));
    *reinterpret_cast<threadgroup half4*>(Bs + bo + 4) = half4((cs1 < b_slices) ? args.b.Read(k_row, 0, cs1) : float4(0.0f));
    ucl::SyncThreads<WorkGroup, Local>();
    mm.run(tA, tB, c0);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>(32, 32));
  c0.store(tC);
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_in < {rows}) {{
    for (int p = 0; p < 2; ++p) {{
      int s = slice0 + a_vec * 2 + p;
      if (s < args.output.Slices()) {{
        int off = a_row * 32 + (a_vec * 2 + p) * 4;
        float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
        args.output.Write(out_v, r_in, 0, s);
      }}
    }}
  }}
}}
"#
                );
                // SAFETY: 128-thread workgroups cover disjoint 32x32 output tiles.
                unsafe {
                    builder.shader(
                        &source,
                        &[(c"a", a), (c"b", b)],
                        &[(
                            c"output",
                            Tensor::new([1, 1, rows as i32, cols as i32], Scalar::F32)?,
                        )],
                        Some([128, rows.div_ceil(32) as u32, cols.div_ceil(32) as u32]),
                        Some([128, 1, 1]),
                    )
                }
                .map(|mut outs| outs.pop().expect("matmul output"))
            } else {
                builder.matmul(a, b)
            }
        }
        (op @ ("Add" | "Mul" | "Sub" | "Div" | "Min" | "Max" | "Pow"), [a, b])
            if attributes.is_empty()
                && version >= if matches!(op, "Min" | "Max") { 8 } else { 7 } =>
        {
            let op = match node.op_type.as_str() {
                "Pow" => Binary::Pow,
                "Add" => Binary::Add,
                "Mul" => Binary::Mul,
                "Sub" => Binary::Sub,
                "Min" => Binary::Min,
                "Max" => Binary::Max,
                _ => Binary::Div,
            };
            let rhs = logical_shape(graph, node.input_values().nth(1).unwrap())?;
            let shape = nxrt_ir::broadcast_shapes(&first, &rhs)
                .map_err(|error| unsupported(node, error))?;
            if shape != logical_shape(graph, output)? {
                return Err(unsupported(
                    node,
                    "binary broadcast shape differs from the declaration",
                ));
            }
            if shape.len() > 4 {
                let (_, ports, _) = crate::folded_broadcast(&[&first, &rhs]).ok_or_else(|| {
                    unsupported(node, "broadcast stride groups exceed device layout")
                })?;
                let left = builder.reshape(a, ports[0])?;
                let right = builder.reshape(b, ports[1])?;
                let result = broadcast_binary(builder, node, op, &left, &right)?;
                builder.reshape(&result, tensor(graph, output)?.shape())
            } else {
                broadcast_binary(builder, node, op, a, b)
            }
        }
        ("Gelu", [x]) | ("GeGLU", [x, _])
            if (node.op_type == "Gelu" && version >= 20) || glu.is_some() =>
        {
            let mut sources = vec![(c"src", x)];
            let product = if let [_, up] = inputs {
                sources.push((c"up", up));
                "res *= args.up.Read(x, y, s, b);"
            } else {
                ""
            };
            let approx = node
                .attr("approximate")
                .and_then(|a| a.as_str())
                .unwrap_or("none");
            let [b, h, w, c] = x.shape();
            let slices = (c as usize).div_ceil(4) as u32;
            let body = match approx {
                "tanh" => {
                    r#"
  float4 v = args.src.Read(x, y, s, b);
  float4 k = ucl::Init<float4>(0.7978845608f) * (v + ucl::Init<float4>(0.044715f) * v * v * v);
  float4 res = select(ucl::Init<float4>(0.5f) * v * (ucl::Init<float4>(1.0f) + tanh(k)), ucl::Init<float4>(0.0f), isinf(v) && (v < ucl::Init<float4>(0.0f)));

"#
                }
                "none" => {
                    r#"
  float4 v = args.src.Read(x, y, s, b);
  float4 z = fabs(v) * ucl::Init<float4>(0.7071067811865475f);
  float4 t = ucl::Init<float4>(1.0f) / (ucl::Init<float4>(1.0f) + ucl::Init<float4>(0.3275911f) * z);
  float4 poly = t * (ucl::Init<float4>(0.254829592f) + t * (ucl::Init<float4>(-0.284496736f) + t * (ucl::Init<float4>(1.421413741f) + t * (ucl::Init<float4>(-1.453152027f) + t * ucl::Init<float4>(1.061405429f)))));
  float4 erf_abs = ucl::Init<float4>(1.0f) - poly * exp(-z * z);
  float4 erf_v = copysign(erf_abs, v);
  float4 res = select(ucl::Init<float4>(0.5f) * v * (ucl::Init<float4>(1.0f) + erf_v), ucl::Init<float4>(0.0f), isinf(v) && (v < ucl::Init<float4>(0.0f)));

"#
                }
                _ => return Err(unsupported(node, "unsupported Gelu approximate mode")),
            };
            let shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int x = ucl::GetGlobalId<1>();
  int b_y = ucl::GetGlobalId<2>();
  int b = b_y / {h};
  int y = b_y % {h};
  if (s >= args.output.Slices() || x >= {w} || b >= {b}) return;
{body}
  {product}
  args.output.Write(res, x, y, s, b);
}}
"#
            );
            // SAFETY: grid coordinates match exact `[b, h, w, c]` tensor bounds.
            unsafe {
                builder.shader(
                    &shader,
                    &sources,
                    &[(c"output", Tensor::new(x.shape(), Scalar::F32)?)],
                    Some([slices, w as u32, (b * h) as u32]),
                    None,
                )
            }
            .map(|mut outs| outs.pop().expect("gelu output"))
        }
        ("LayerNormalization", [x, scale] | [x, scale, _])
            if version >= 17
                && node.outputs().len() == 1
                && node
                    .attr("stash_type")
                    .and_then(|a| a.as_int())
                    .unwrap_or(1)
                    == 1 =>
        {
            let raw_axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1);
            let norm_axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank)
                .map_err(|error| unsupported(node, error))?[0];
            let eps = node
                .attr("epsilon")
                .and_then(|a| a.as_float())
                .unwrap_or(1e-5);
            if !eps.is_finite() || eps < 0.0 || kept.len() > 4 {
                return Err(unsupported(
                    node,
                    "LayerNormalization invalid epsilon or rank",
                ));
            }
            let mut mask = 0u32;
            for (slot, &logical) in kept.iter().enumerate() {
                if logical >= norm_axis {
                    mask |= 1u32 << (4 - kept.len() + slot);
                }
            }
            if subgroup
                && mask == 8
                && let Some(y) = row_layer::emit(builder, x, scale, inputs.get(2), eps)?
            {
                return Ok(y);
            }
            let normed = normalize_centered(builder, x, mask, eps, CenteredNorm::Layer)?;
            let scale_shape = logical_shape(graph, node.inputs()[1].unwrap())?;
            let scale_wire = aligned_wire(&scale_shape, &first)
                .ok_or_else(|| unsupported(node, "LayerNormalization scale exceeds BHWC limits"))?;
            let scale_aligned = builder.reshape(scale, scale_wire)?;
            let scaled = builder.binary(Binary::Mul, &normed, &scale_aligned)?;
            if let Some(bias) = inputs.get(2) {
                let bias_shape = logical_shape(graph, node.inputs()[2].unwrap())?;
                let bias_wire = aligned_wire(&bias_shape, &first).ok_or_else(|| {
                    unsupported(node, "LayerNormalization bias exceeds BHWC limits")
                })?;
                let bias_aligned = builder.reshape(bias, bias_wire)?;
                builder.binary(Binary::Add, &scaled, &bias_aligned)
            } else {
                Ok(scaled)
            }
        }
        ("RMSNormalization", [x, scale]) => {
            let scale_shape = logical_shape(graph, node.input_values().nth(1).unwrap())?;
            let spec = crate::layer_normalization::graph_rms_fp32(node, graph, version)
                .ok_or_else(|| unsupported(node, format!("RMSNormalization cannot use input shape {first:?} with scale shape {scale_shape:?}; use broadcastable FP32 ports, FLOAT stash and a valid suffix axis")))?;
            let scale_wire = aligned_wire(&scale_shape, &first)
                .ok_or_else(|| unsupported(node, "RMSNormalization scale exceeds BHWC limits"))?;
            let scale = builder.reshape(scale, scale_wire)?;
            spec.emit_graph_rms(builder, x, &scale, &kept, subgroup)
        }
        ("Swish", [x]) | ("SwiGLU", [x, _]) => {
            let mut sources = vec![(c"input", x)];
            let (alpha, product) =
                if let (Some(nxrt_ir::standard_math::Math::SwiGlu { alpha }), [_, up]) =
                    (glu, inputs)
                {
                    sources.push((c"up", up));
                    (alpha, "result *= args.up.Read(x, y, slice, b);")
                } else {
                    (
                        crate::elementwise::swish_alpha(node, version)
                            .ok_or_else(|| unsupported(node, "invalid Swish signature or alpha"))?,
                        "",
                    )
                };
            let activation = float_swish(alpha);
            let source = format!(
                r#"
MAIN_FUNCTION($0) {{
  int linear_x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  int b = linear_x / args.output.Width();
  int x = linear_x % args.output.Width();
  if (b >= args.output.Batch() || y >= args.output.Height() || slice >= args.output.Slices()) return;
  float4 result = args.input.Read(x, y, slice, b);
  {activation}
  {product}
  args.output.Write(result, x, y, slice, b);
}}
"#
            );
            // SAFETY: elementwise single-dispatch Swish reads and writes the same checked geometry.
            let result = unsafe {
                builder.shader(
                    &source,
                    &sources,
                    &[(c"output", tensor(graph, output)?)],
                    None,
                    None,
                )
            }?;
            Ok(result[0].clone())
        }
        ("Reciprocal" | "Relu" | "Softplus" | "Cos" | "Sin", [x])
            if attributes.is_empty()
                && let Some(crate::Lowering::Elementwise {
                    code: opcode,
                    inputs: 1,
                }) = crate::opcode(node, version) =>
        {
            let shader = crate::unary_shader::shader_source(opcode)?;
            // SAFETY: this shared unary shader reads and writes the same checked geometry.
            let result = unsafe {
                builder.shader(
                    &shader,
                    &[(c"input", x)],
                    &[(c"output", tensor(graph, output)?)],
                    None,
                    None,
                )
            }?;
            Ok(result[0].clone())
        }
        ("Tanh", [x]) if attributes.is_empty() && version >= 6 => builder.unary(Unary::Tanh, x),
        ("Log", [x]) if attributes.is_empty() && version >= 6 => builder.unary(Unary::Log, x),
        ("Exp", [x]) if attributes.is_empty() && version >= 6 => builder.unary(Unary::Exp, x),
        ("Abs", [x]) if attributes.is_empty() && version >= 6 => builder.unary(Unary::Abs, x),
        ("Sign", [x]) if attributes.is_empty() && version >= 9 => builder.unary(Unary::Sign, x),
        ("Neg", [x]) if attributes.is_empty() && version >= 6 => builder.unary(Unary::Neg, x),
        ("Sqrt", [x]) if attributes.is_empty() && version >= 6 => builder.unary(Unary::Sqrt, x),
        ("Sigmoid", [x]) if attributes.is_empty() && version >= 6 => {
            builder.unary(Unary::Sigmoid, x)
        }
        ("Softmax", [x])
            if version >= 13
                && rank > 0
                && axis(-1) == Some(3)
                && (attributes.is_empty()
                    || (attributes.len() == 1
                        && node.attr("axis").and_then(|a| a.as_int()).and_then(axis)
                            == Some(3))) =>
        {
            builder.softmax(x)
        }
        ("Transpose", [x])
            if version >= 1
                && (attributes.is_empty()
                    || (attributes.len() == 1 && node.attr("perm").is_some())) =>
        {
            let perm = if let Some(value) = node.attr("perm") {
                value
                    .as_ints()
                    .ok_or_else(|| unsupported(node, "perm must be an integer list"))?
                    .to_vec()
            } else {
                (0..rank as i64).rev().collect()
            };
            let unique: std::collections::HashSet<_> = perm.iter().copied().collect();
            if unique.len() != rank
                || perm.len() != rank
                || perm.iter().any(|&index| !(0..rank as i64).contains(&index))
            {
                return Err(unsupported(
                    node,
                    "perm must permute the logical input axes",
                ));
            }
            let shape: Vec<_> = perm.iter().map(|&axis| first[axis as usize]).collect();
            if shape != logical_shape(graph, output)? {
                return Err(unsupported(
                    node,
                    "Transpose shape differs from the declaration",
                ));
            }
            if first.len() == 2 && perm == [1, 0] && dtype == DataType::Float32 {
                return transpose_matrix(builder, x, &first);
            }
            if index_transpose {
                // Treat the two words of each INT64 as a trailing axis that
                // stays innermost regardless of the logical permutation.
                let target = tensor(graph, output)?.shape();
                let mut src = first;
                let mut dst = shape;
                let mut axes = perm;
                axes.push(rank as i64);
                src.push(2);
                dst.push(2);
                emit_nd_transpose(builder, node, x, &src, &dst, &axes, (target, Scalar::I32))
            } else if kept.len() > 4 || retained_axes(&shape).len() > 4 {
                let target = tensor(graph, output)?.shape();
                emit_nd_transpose(
                    builder,
                    node,
                    x,
                    &first,
                    &shape,
                    &perm,
                    (target, Scalar::F32),
                )
            } else {
                let shift = 4 - kept.len();
                let mut axes = [0, 1, 2, 3];
                let logical = perm
                    .into_iter()
                    .filter_map(|axis| kept.iter().position(|&index| index == axis as usize));
                for (target, index) in axes[shift..].iter_mut().zip(logical) {
                    *target = (shift + index) as u32;
                }
                builder.transpose(x, axes)
            }
        }
        _ => {
            return Err(unsupported(
                node,
                format!("unsupported signature at opset {version}"),
            ));
        }
    };
    value.map_err(|error| unsupported(node, error))
}
