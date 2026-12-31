//! Native 16-bit projections. The graph transports two elements per I32 word.
//! Matrix strides are logical element strides, independent of the BHWC axes.
use super::*;
use nxrt_ir::gemm::GemmGeometry;

/// One contiguous vector broadcast over all leading axes.
pub(super) fn channel_bias(value: &nxrt_ir::Value, rank: usize, width: usize) -> bool {
    value.tensor_shape().is_some_and(|dims| {
        dims.len() <= rank
            && dims.split_last().is_some_and(|(last, outer)| {
                last.as_static() == Some(width) && outer.iter().all(|d| d.as_static() == Some(1))
            })
    })
}

pub(super) fn is_product(graph: &Graph, node: &Node) -> bool {
    node.is_default_domain()
        && matches!(node.op_type.as_str(), "Gemm" | "MatMul")
        && node.input_values().next().is_some_and(|x| {
            matches!(
                graph.value(x).dtype(),
                DataType::Float16 | DataType::BFloat16
            )
        })
}

pub(super) struct Projection {
    dtype: DataType,
    trans_b: bool,
    epilogue: Epilogue,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Epilogue {
    None,
    GemmBias,
    RoundedBias,
    RoundedBiasResidual,
}

// Four SIMD groups can reuse each input across twice as many outputs on
// large products. The FP32 epilogue needs one workgroup tile of scratch.
pub(super) fn projection_tile(rows: usize, k: usize, n: usize, bytes: usize) -> Option<usize> {
    if rows < 4 || !k.is_multiple_of(8) || !n.is_multiple_of(8) {
        return None;
    }
    [64_usize, 32].into_iter().find(|&tile| {
        (tile == 32 || rows.min(k).min(n) >= 128) && tile * tile * size_of::<f32>() <= bytes
    })
}

static BIAS: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, w, bias) => {
            product = Gemm(x, w)
            shifted = Add(product, bias) | Add(bias, product)
            return shifted
        }",
    )
});

static RESIDUAL: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(x, w, bias, skip) => {
            product = Gemm(x, w)
            shifted = Add(product, bias) | Add(bias, product)
            out = Add(shifted, skip) | Add(skip, shifted)
            return out
        }",
    )
});

pub(super) fn biased_projections(
    g: &Graph,
    matcher: &MatchSession<'_>,
    skipped: &mut std::collections::HashSet<NodeId>,
    affine: &affine_projection::Plan,
    scratch: usize,
    selection: &mut selection::Selection<'_>,
    admit: impl Fn(&fixed::Rounded) -> bool,
) -> HashMap<NodeId, fixed::Rounded> {
    let mut found = HashMap::new();
    // Reserve longer chains first. A shared or exported bias result can
    // still consume its private product in the shorter pattern.
    for (pattern, residual) in [(&*RESIDUAL, true), (&*BIAS, false)] {
        for add in g.nodes().values().filter(|node| node.op_type == "Add") {
            if found.contains_key(&add.id())
                || skipped.contains(&add.id())
                || crate::elementwise::narrow_add_ports(add, g, g.effective_opset(add).unwrap_or(0))
                    .is_none()
            {
                continue;
            }
            let _ = matcher.visit_at(pattern, add.id(), closed_options(), |matched| {
                let product = capture_node(&matched, "product")?;
                let shifted = capture_node(&matched, "shifted")?;
                let bias = capture_value(&matched, "bias")?;
                let skip = residual
                    .then(|| capture_value(&matched, "skip"))
                    .transpose()?;
                let output = capture_value(&matched, if residual { "out" } else { "shifted" })?;
                let bias_add = g.node(shifted);
                if !no_artifacts_or_overload(g, &matched)
                    || matched.nodes().iter().any(|id| skipped.contains(id))
                    || affine.products.contains_key(&product)
                    || residual
                        && crate::elementwise::narrow_add_ports(
                            bias_add,
                            g,
                            g.effective_opset(bias_add).unwrap_or(0),
                        )
                        .is_none()
                {
                    return Ok(true);
                }
                let Some((geo, _)) = Projection::transposed_product(g, g.node(product), scratch)
                else {
                    return Ok(true);
                };
                let Ok(shape) = logical_shape(g, output) else {
                    return Ok(true);
                };
                if !channel_bias(g.value(bias), shape.len(), geo.n)
                    || [
                        capture_value(&matched, "product")?,
                        capture_value(&matched, "shifted")?,
                    ]
                    .into_iter()
                    .chain(skip)
                    .any(|id| logical_shape(g, id).ok().as_ref() != Some(&shape))
                {
                    return Ok(true);
                }
                let op = fixed::Rounded {
                    x: capture_value(&matched, "x")?,
                    weights: capture_value(&matched, "w")?,
                    bias,
                    residual: skip,
                    output,
                };
                if op.geometry(g).is_none() {
                    return Ok(true);
                }
                let members = [product].into_iter().chain(residual.then_some(shifted));
                if !selection.commit(
                    selection::Candidate::new(add.id(), members),
                    skipped,
                    || admit(&op),
                ) {
                    return Ok(true);
                }
                found.insert(add.id(), op);
                Ok(false)
            });
        }
    }
    found
}

pub(super) fn projection_scratch(info: &ffi::NxrtDriftDeviceInfo) -> usize {
    if info.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_TENSOR_OPS) != 0
        && crate::drift::builder::supports_x(info, 128)
    {
        info.max_workgroup_bytes as usize
    } else {
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RoundedKernel {
    Tiled,
    SeparateAdds,
}
impl RoundedKernel {
    pub(super) fn select(geo: GemmGeometry, scratch: usize, enabled: impl Fn() -> bool) -> Self {
        *nxrt_ep_api::registry::select_kernel(&[Self::Tiled, Self::SeparateAdds], |kind| match kind
        {
            Self::Tiled => projection_tile(geo.rows, geo.k, geo.n, scratch).is_some() && enabled(),
            Self::SeparateAdds => true,
        })
        .expect("separate narrow Adds are always registered")
        .implementation
    }
}

impl fixed::Rounded {
    pub(super) fn emit(
        &self,
        g: &Graph,
        node: &Node,
        builder: &mut Builder,
        values: &mut HashMap<ValueId, Value>,
        subgroup: bool,
        kernel: RoundedKernel,
    ) -> Result<Value> {
        let fused = kernel == RoundedKernel::Tiled;
        let projection = Projection {
            dtype: g.value(self.x).dtype(),
            trans_b: true,
            epilogue: if !fused {
                Epilogue::None
            } else if self.residual.is_some() {
                Epilogue::RoundedBiasResidual
            } else {
                Epilogue::RoundedBias
            },
        };
        let inputs = node
            .input_values()
            .map(|id| bind_value(g, builder, values, id))
            .collect::<Result<Vec<_>>>()?;
        if fused {
            return projection.emit(g, node, builder, &inputs, self.output, subgroup);
        }
        let mut result = projection.emit(g, node, builder, &inputs[..2], self.output, subgroup)?;
        for (v, rhs) in [self.bias]
            .into_iter()
            .chain(self.residual)
            .zip(&inputs[2..])
        {
            result = operators::packed_binary(
                g,
                builder,
                node,
                [(self.output, &result), (v, rhs)],
                self.output,
                subgroup,
                crate::ADD_CODE,
            )?;
        }
        Ok(result)
    }
}

impl Projection {
    pub(super) fn parse(g: &Graph, node: &Node) -> Option<Self> {
        if !cfg!(target_endian = "little")
            || !is_product(g, node)
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
        {
            return None;
        }
        let trans_b = match node.op_type.as_str() {
            "Gemm" => nxrt_ir::gemm::linear_trans_b(g, node)?,
            "MatMul"
                if g.effective_opset(node)? >= 13
                    && node.attributes.is_empty()
                    && node.inputs().len() == 2 =>
            {
                false
            }
            _ => return None,
        };
        let ([Some(x), Some(w), ..], [Some(y)]) = (node.inputs(), node.outputs()) else {
            return None;
        };
        let dtype = g.value(*x).dtype();
        if node
            .input_values()
            .chain([*y])
            .any(|id| g.value(id).dtype() != dtype)
        {
            return None;
        }
        let a = g.value(*x).tensor_shape()?;
        let b = g.value(*w).tensor_shape()?;
        let axes = nxrt_ir::gemm::GemmAxes::new(a.len(), b.len(), false, trans_b, true).ok()?;
        // A dynamic slice can lose its static contraction width. The weight
        // still fixes K and concrete lowering rechecks both operand shapes.
        let k = b[axes.b_k].as_static()?;
        let n = b[1 - axes.b_k].as_static()?;
        if k == 0
            || n == 0
            || a[axes.a_k].as_static().is_some_and(|inner| inner != k)
            || !axes
                .output_dims(a, b)
                // Shape inference may mint separate symbols for the same
                // sliced extent. Concrete specialization checks the values.
                .map(|dim| dim.as_static())
                .eq(g
                    .value(*y)
                    .tensor_shape()?
                    .iter()
                    .map(|dim| dim.as_static()))
        {
            return None;
        }
        let bias = node.inputs().get(2).copied().flatten();
        if bias.is_some_and(|c| !channel_bias(g.value(c), a.len(), n)) {
            return None;
        }
        Some(Self {
            dtype,
            trans_b,
            epilogue: if bias.is_some() {
                Epilogue::GemmBias
            } else {
                Epilogue::None
            },
        })
    }

    pub(super) fn transposed_product(
        g: &Graph,
        node: &Node,
        scratch: usize,
    ) -> Option<(GemmGeometry, usize)> {
        let plan = Self::parse(g, node)?;
        if !plan.trans_b || plan.epilogue != Epilogue::None {
            return None;
        }
        let geo = plan.geometry(g, node, node.outputs()[0]?).ok()?;
        // Preserve the standalone projection tile and reduction order.
        let tile = projection_tile(geo.rows, geo.k, geo.n, scratch)?;
        Some((geo, tile))
    }

    fn geometry(&self, g: &Graph, node: &Node, output: ValueId) -> Result<GemmGeometry> {
        let a = logical_shape(g, node.inputs()[0].unwrap())?;
        let b = logical_shape(g, node.inputs()[1].unwrap())?;
        let geo = GemmGeometry::new(&a, &b, false, self.trans_b, true)
            .map_err(|e| unsupported(node, e))?;
        geo.validate_output(&a, &b, &logical_shape(g, output)?)
            .map_err(|e| unsupported(node, e))?;
        let GemmGeometry {
            rows,
            k,
            n,
            elements,
            ..
        } = geo;
        if rows == 0
            || [rows * k, n * k, elements]
                .into_iter()
                .any(|size| size > i32::MAX as usize)
        {
            return Err(unsupported(
                node,
                "16-bit matrix ports require nonempty tensors within signed index limits",
            ));
        }
        Ok(geo)
    }

    pub(super) fn emit(
        self,
        g: &Graph,
        node: &Node,
        builder: &mut Builder,
        inputs: &[Value],
        output: ValueId,
        subgroup: bool,
    ) -> Result<Value> {
        self.emit_dense(
            node,
            builder,
            inputs,
            self.geometry(g, node, output)?,
            tensor(g, output)?,
            subgroup,
        )
    }
    pub(super) fn transposed(dtype: DataType) -> Self {
        Self {
            dtype,
            trans_b: true,
            epilogue: Epilogue::None,
        }
    }
    pub(super) fn emit_dense(
        &self,
        node: &Node,
        builder: &mut Builder,
        inputs: &[Value],
        geo: GemmGeometry,
        target: Tensor,
        subgroup: bool,
    ) -> Result<Value> {
        let arity = match self.epilogue {
            Epilogue::None => 2,
            Epilogue::GemmBias | Epilogue::RoundedBias => 3,
            Epilogue::RoundedBiasResidual => 4,
        };
        if inputs.len() != arity {
            return Err(unsupported(
                node,
                "expected the declared projection operands",
            ));
        }

        let GemmGeometry { rows, k, n, .. } = geo;
        let mut ports = Vec::new();
        for ((name, value), count) in [c"x", c"weights", c"bias", c"residual"]
            .into_iter()
            .zip(inputs)
            .zip([rows * k, n * k, n, geo.elements])
        {
            if value.shape() != [1, 1, 1, count.div_ceil(2) as i32] {
                return Err(unsupported(node, "expected a flat packed matrix port"));
            }
            ports.push((name, value));
        }
        let tile = if builder.supports_tensor_ops()? && builder.supports_x_workgroup(128)? {
            projection_tile(rows, k, n, builder.max_workgroup_bytes()? as usize)
        } else {
            None
        };
        if matches!(
            self.epilogue,
            Epilogue::RoundedBias | Epilogue::RoundedBiasResidual
        ) && tile.is_none()
        {
            return Err(unsupported(
                node,
                "rounded projection requires tensor tiles",
            ));
        }
        let reduce = tile.is_none()
            && self.trans_b
            && subgroup
            && k >= 32
            && builder.supports_x_workgroup(32)?;
        let (source, grid, group) = self.shader(geo, tile, reduce);
        // SAFETY: all handles span ceil(numel/2) words. Each result element
        // has one writer. Only the final lane initializes an odd padding half.
        let result =
            unsafe { builder.shader(&source, &ports, &[(c"output", target)], Some(grid), group) }?;
        Ok(result[0].clone())
    }

    fn shader(
        &self,
        geo: GemmGeometry,
        tile: Option<usize>,
        reduce: bool,
    ) -> (String, [u32; 3], Option<[u32; 3]>) {
        let GemmGeometry {
            rows,
            k,
            n,
            elements,
            ..
        } = geo;
        let elem = if self.dtype == DataType::Float16 {
            "half"
        } else {
            "bfloat"
        };
        let bias = if self.epilogue == Epilogue::GemmBias {
            format!(" + float(reinterpret_cast<device const {elem}*>(args.bias.GetHandle())[col])")
        } else {
            String::new()
        };
        let prefix = format!(
            r#"
MAIN_FUNCTION($0) {{
  device {elem}* x = reinterpret_cast<device {elem}*>(args.x.GetHandle());
  device {elem}* w = reinterpret_cast<device {elem}*>(args.weights.GetHandle());
  device {elem}* y = reinterpret_cast<device {elem}*>(args.output.GetHandle());
"#
        );
        if let Some(tile) = tile {
            // Tiled N and K are multiples of eight. The bias port therefore
            // holds exactly N/2 words and the weights hold N*K/2 in either
            // orientation. Recover K without specializing each input width.
            let (dimensions, k) = if self.epilogue == Epilogue::None {
                let words = k / 2;
                let dims = format!(
                    r#"int rows = args.x.Channels() / {words};
  int cols = args.weights.Channels() / {words};"#
                );
                (dims, k.to_string())
            } else {
                let dims = r#"int cols = args.bias.Channels() * 2;
  int depth = args.weights.Channels() / args.bias.Channels();
  int rows = args.x.Channels() / (depth / 2);"#;
                (dims.to_owned(), "depth".to_owned())
            };
            let area = tile * tile;
            let rhs = if self.trans_b {
                format!(
                    "auto rhs = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(w + col0 * {k}, dextents<int32_t, 2>({k}, min({tile}, cols - col0)));"
                )
            } else {
                format!(
                    "auto bank = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(w, dextents<int32_t, 2>(cols, {k})); auto rhs = bank.slice(col0, 0);"
                )
            };
            // Packed ports guarantee word alignment only. Use packed_uint2
            // to access four halves without assuming an eight-byte offset.
            // N is divisible by eight even on a partial final tile.
            let finish = match self.epilogue {
                Epilogue::None => String::new(),
                Epilogue::GemmBias => format!(
                    r#"
      device const packed_uint2* bias = reinterpret_cast<device const packed_uint2*>(args.bias.GetHandle());
      accum += float4(as_type<{elem}4>(uint2(bias[col / 4])));"#
                ),
                // Each explicit ONNX result rounds to its declared type.
                // Reassociation across either narrowing changes a diffusion trajectory.
                Epilogue::RoundedBias | Epilogue::RoundedBiasResidual => {
                    let finish = if self.epilogue == Epilogue::RoundedBiasResidual {
                        format!(
                            r#"device const packed_uint2* residual = reinterpret_cast<device const packed_uint2*>(args.residual.GetHandle());
        accum = float4(shifted) + float4(as_type<{elem}4>(uint2(residual[index])));"#
                        )
                    } else {
                        "accum = float4(shifted);".to_owned()
                    };
                    format!(
                        r#"
      {{
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        device const packed_uint2* bias = reinterpret_cast<device const packed_uint2*>(args.bias.GetHandle());
        {elem}4 product = {elem}4(accum);
        {elem}4 shifted = {elem}4(float4(product) + float4(as_type<{elem}4>(uint2(bias[col / 4]))));
        {finish}
      }}"#
                    )
                }
            };
            let store = format!(
                r#"
  for (int i = ucl::GetLocalId<0>() * 4; i < {area}; i += 128 * 4) {{
    int row = row0 + i / {tile};
    int col = col0 + i % {tile};
    if (row < rows && col < cols) {{
      int index = (row * cols + col) / 4;
      float4 accum = float4(tile[i], tile[i+1], tile[i+2], tile[i+3]);
      {finish}
      reinterpret_cast<device packed_uint2*>(y)[index] = as_type<uint2>({elem}4(accum));
    }}
  }}"#
            );
            let trans = self.trans_b;
            let src = format!(
                r#"{prefix}
  {dimensions}
  int row0 = ucl::GetGroupId<1>() * {tile};
  int col0 = ucl::GetGroupId<2>() * {tile};
  auto lhs = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
      x + row0 * {k}, dextents<int32_t, 2>({k}, min({tile}, rows - row0)));
  {rhs}
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor({tile}, {tile}, mpp::tensor_ops::dynamic_length_v<int>, false, {trans}, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<4>> mm;
  auto acc = mm.get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), float>();
  mm.run(lhs, rhs, acc);
  threadgroup float tile[{area}];
  auto dst = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      tile, dextents<int32_t, 2>({tile}, {tile}));
  acc.store(dst);
  ucl::SyncThreads<WorkGroup, Local>();
{store}
}}
"#
            );
            return (
                src,
                [128, rows.div_ceil(tile) as u32, n.div_ceil(tile) as u32],
                Some([128, 1, 1]),
            );
        }
        let (id, first, step, finish, grid, group) = if reduce {
            (
                "ucl::GetGroupId<1>()",
                "ucl::GetLocalId<0>()",
                32,
                "acc = simd_sum(acc); if (ucl::GetLocalId<0>() != 0) return;",
                [32, elements as u32, 1],
                Some([32, 1, 1]),
            )
        } else {
            (
                "ucl::GetGlobalId<0>()",
                "0",
                1,
                "",
                [elements as u32, 1, 1],
                None,
            )
        };
        let index = if self.trans_b {
            format!("col * {k} + d")
        } else {
            format!("d * {n} + col")
        };
        let padding = if elements % 2 == 1 {
            format!("if (idx == {}) y[{elements}] = {elem}(0);", elements - 1)
        } else {
            String::new()
        };
        let src = format!(
            r#"{prefix}
  uint idx = {id};
  if (idx >= {elements}u) return;
  uint row = idx / {n}u;
  uint col = idx % {n}u;
  float acc = 0.0f;
  for (uint d = {first}; d < {k}u; d += {step}u)
    acc = fma(float(x[row * {k} + d]), float(w[{index}]), acc);
  {finish}
  y[idx] = {elem}(acc{bias});
  {padding}
}}
"#
        );
        (src, grid, group)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, compute_contiguous_strides, static_shape};
    fn graph(dtype: DataType, rows: usize, k: usize, n: usize, trans: bool, bias: bool) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_value(dtype, static_shape([1, rows, k]));
        let w = g.create_value(dtype, static_shape(if trans { [n, k] } else { [k, n] }));
        let y = g.create_value(dtype, static_shape([1, rows, n]));
        let mut inputs = vec![x, w];
        if bias {
            inputs.push(g.create_value(dtype, static_shape([n])));
        }
        let mut node = Node::new(
            NodeId(0),
            if trans || bias { "Gemm" } else { "MatMul" },
            inputs.iter().copied().map(Some).collect(),
            vec![y],
        );
        if trans {
            node.attributes.insert("transB".into(), Attribute::Int(1));
        }
        g.set_inputs(inputs);
        g.set_outputs(vec![y]);
        g.insert_node(node);
        g
    }

    fn biased_graph(dtype: DataType, rows: usize, reverse: bool, residual: bool) -> Graph {
        let mut g = graph(dtype, rows, 128, 136, true, false);
        let product = g.outputs()[0];
        let bias = g.create_value(
            dtype,
            if reverse {
                static_shape([1, 1, 136])
            } else {
                static_shape([136])
            },
        );
        let [skip, shifted, output] =
            std::array::from_fn(|_| g.create_value(dtype, static_shape([1, rows, 136])));
        g.add_input(bias);

        let add = |id, a, b, out| {
            let mut inputs = vec![Some(a), Some(b)];
            if reverse {
                inputs.reverse();
            }
            Node::new(NodeId(id), "Add", inputs, vec![out])
        };
        g.insert_node(add(1, product, bias, shifted));
        if residual {
            g.add_input(skip);
            g.insert_node(add(2, shifted, skip, output));
            g.set_outputs(vec![output]);
        } else {
            g.set_outputs(vec![shifted]);
        }
        g
    }

    #[test]
    fn residual_projection_requires_two_private_results() {
        let plan = |g: &Graph| {
            let mut skipped = Default::default();
            let found = biased_projections(
                g,
                &MatchSession::new(g).unwrap(),
                &mut skipped,
                &Default::default(),
                16384,
                &mut selection::Selection::new(g, &g.topological_order().unwrap()),
                |_| true,
            );
            (found.len(), skipped.len())
        };
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for reverse in [false, true] {
                let g = biased_graph(dtype, 129, reverse, true);
                assert_eq!(plan(&g), (1, 2));
                assert_eq!(plan(&biased_graph(dtype, 129, reverse, false)), (1, 1));
                assert_eq!(plan(&biased_graph(dtype, 3, reverse, false)), (0, 0));
                for id in [0, 1] {
                    let mut exposed = biased_graph(dtype, 129, reverse, true);
                    exposed.add_output(exposed.node(NodeId(id)).outputs()[0].unwrap());
                    // Exporting the shifted result prevents only the residual fusion.
                    let expected = if id == 0 { (0, 0) } else { (1, 1) };
                    assert_eq!(plan(&exposed), expected);
                }
                assert_eq!(plan(&biased_graph(dtype, 127, reverse, true)), (1, 2));
                assert_eq!(plan(&biased_graph(dtype, 3, reverse, true)), (0, 0));
            }
        }
    }

    #[test]
    fn rounded_dispatch_checks_scratch_before_observing_policy() {
        let geo = GemmGeometry::new(&[1, 31, 128], &[136, 128], false, true, true).unwrap();
        let min = 32 * 32 * size_of::<f32>();
        assert_eq!(
            RoundedKernel::select(geo, min - 1, || panic!(
                "ineligible device must not report a skip"
            )),
            RoundedKernel::SeparateAdds
        );
        assert_eq!(
            RoundedKernel::select(geo, min, || false),
            RoundedKernel::SeparateAdds
        );
        assert_eq!(
            RoundedKernel::select(geo, min, || true),
            RoundedKernel::Tiled
        );
    }

    #[test]
    fn rounded_projection_rechecks_wire_ports_and_add_order() -> anyhow::Result<()> {
        for residual in [false, true] {
            let mut g = biased_graph(DataType::Float16, 31, true, residual);
            FuseRounded.run(&mut g, &PassContext::new())?;
            assert_eq!(g.nodes().len(), 1);
            let n = g.nodes().values().next().unwrap();
            assert_eq!(n.op_type, "RoundedProjection");
            assert!(standalone_graph_op(&g, n));
            assert_eq!(n.input_values().collect::<Vec<_>>(), g.inputs());
            let ids = g.inputs().to_vec();
            let mut malformed = g.clone();
            malformed
                .value_mut(ids[2])
                .set_tensor_facts(DataType::Float16, static_shape([136, 1]));
            assert!(!admits_source(&malformed));
            let mut mixed = g.clone();
            mixed
                .value_mut(ids[0])
                .set_tensor_facts(DataType::BFloat16, static_shape([1, 31, 128]));
            assert!(!admits_source(&mixed));
            if residual {
                g.value_mut(ids[3])
                    .set_tensor_facts(DataType::Float16, static_shape([1, 136, 31]));
                assert!(!admits_source(&g));
            }
        }
        let mut g = biased_graph(DataType::Float16, 31, false, false);
        g.node_mut(NodeId(0))
            .attributes_mut()
            .insert("alpha".into(), Attribute::Float(0.5));
        FuseRounded.run(&mut g, &PassContext::new())?;
        assert_eq!(g.nodes().len(), 2);
        Ok(())
    }

    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_residual_projection_keeps_both_rounding_points() -> anyhow::Result<()> {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let encode = |x: f32| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(x).to_bits()
                } else {
                    half::bf16::from_f32(x).to_bits()
                }
            };
            let decode = |x: u16| {
                if dtype == DataType::Float16 {
                    half::f16::from_bits(x).to_f32()
                } else {
                    half::bf16::from_bits(x).to_f32()
                }
            };
            for rows in [31, 129] {
                let data = [rows * 128, 136 * 128, 136, rows * 136].map(|n| {
                    (0..n)
                        .map(|i| encode(((i * 37 % 151) as f32 - 75.) / 83.))
                        .collect::<Vec<_>>()
                });
                let inputs = data.each_ref().map(Vec::as_slice);
                let product = run_typed_metal(
                    &graph(dtype, rows, 128, 136, true, false),
                    &inputs[..2],
                    dtype,
                    0xdead,
                )?;
                for reverse in [false, true] {
                    let biased = run_typed_metal(
                        &biased_graph(dtype, rows, reverse, false),
                        &inputs[..3],
                        dtype,
                        0xdead,
                    )?;
                    let actual = run_typed_metal(
                        &biased_graph(dtype, rows, reverse, true),
                        &inputs,
                        dtype,
                        0xdead,
                    )?;
                    #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
                    for (residual, expected) in [(false, &biased), (true, &actual)] {
                        use crate::drift::tests::decoder_block::host_run;
                        check_replay(
                            biased_graph(dtype, rows, reverse, residual),
                            crate::fusion::Rules::DriftHalfBias,
                            "RoundedProjection",
                            |exe| {
                                let pack = |v: &[u16]| {
                                    v.chunks_exact(2)
                                        .map(|pair| {
                                            f32::from_bits(
                                                u32::from(pair[0]) | (u32::from(pair[1]) << 16),
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                };
                                let mut buffers = data.iter().map(|d| pack(d)).collect::<Vec<_>>();
                                buffers.push(vec![f32::NAN; expected.len() / 2]);
                                let slots = if residual { 4 } else { 3 };
                                host_run(exe, &mut buffers, &[0, 1, 2, 3][..slots], &[4])?;
                                assert!(
                                    buffers[4]
                                        .iter()
                                        .zip(pack(expected))
                                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                                    "replay changed {dtype:?} rows={rows} reversed={reverse} residual={residual}"
                                );
                                Ok(())
                            },
                        )?;
                    }
                    for (i, &value) in actual.iter().enumerate() {
                        let shifted = encode(decode(product[i]) + decode(data[2][i % 136]));
                        assert_eq!(biased[i], shifted, "bias {dtype:?} element {i}");
                        assert_eq!(
                            value,
                            encode(decode(shifted) + decode(data[3][i])),
                            "{dtype:?} element {i}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn tiled_projection_reuses_source_across_dimensions() {
        for trans_b in [false, true] {
            for epilogue in [
                Epilogue::None,
                Epilogue::GemmBias,
                Epilogue::RoundedBias,
                Epilogue::RoundedBiasResidual,
            ] {
                let projection = Projection {
                    dtype: DataType::Float16,
                    trans_b,
                    epilogue,
                };
                let shader = |rows, k, n| {
                    let b = if trans_b { [n, k] } else { [k, n] };
                    let geo = GemmGeometry::new(
                        &[rows, k],
                        &b,
                        false,
                        trans_b,
                        epilogue == Epilogue::GemmBias,
                    )
                    .unwrap();
                    projection.shader(geo, projection_tile(rows, k, n, 16384), false)
                };
                let (source, grid, _) = shader(129, 128, 136);
                let (other, larger, _) = shader(256, 128, 320);
                assert_eq!(source, other);
                assert_ne!(grid, larger);
                assert_eq!(
                    source == shader(129, 256, 136).0,
                    epilogue != Epilogue::None
                );
                assert_ne!(source, shader(37, 128, 136).0);
            }
        }
    }

    #[test]
    fn projection_tiles_respect_scratch_and_edge_dimensions() {
        for (rows, k, n, bytes, tile) in [
            (3, 128, 128, 16384, None),
            (4, 128, 128, 4096, Some(32)),
            (32, 129, 128, 16384, None),
            (32, 128, 132, 16384, None),
            (129, 128, 136, 16384, Some(64)),
            (128, 128, 128, 16383, Some(32)),
            (128, 128, 128, 4095, None),
            (127, 128, 128, 16384, Some(32)),
            (128, 120, 128, 16384, Some(32)),
            (128, 128, 120, 16384, Some(32)),
        ] {
            assert_eq!(projection_tile(rows, k, n, bytes), tile);
            let Some(side) = tile else { continue };
            let geo = GemmGeometry::new(&[rows, k], &[n, k], false, true, true).unwrap();
            let projection = Projection {
                dtype: DataType::Float16,
                trans_b: true,
                epilogue: Epilogue::GemmBias,
            };
            let (src, grid, group) = projection.shader(geo, tile, false);
            assert_eq!(
                grid,
                [128, rows.div_ceil(side) as u32, n.div_ceil(side) as u32]
            );
            assert_eq!(group, Some([128, 1, 1]));
            assert!(src.contains(&format!("matmul2d_descriptor({side}, {side},")));
            assert!(src.contains(&format!("threadgroup float tile[{}]", side * side)));
            assert!(src.contains("reinterpret_cast<device packed_uint2*>(y)[index]"));
        }
    }

    #[test]
    fn standalone_half_projection_uses_weight_width_when_slice_width_is_symbolic() {
        use nxrt_ir::{Dim, SymbolId};
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let mut g = graph(dtype, 2, 16, 8, true, false);
            let x = g.inputs()[0];
            let mut shape = static_shape([1, 2, 16]);
            shape[2] = Dim::Symbolic(SymbolId(0));
            g.value_mut(x).set_shape(shape);
            assert!(standalone_graph_op(&g, g.node(NodeId(0))));
            let y = g.outputs()[0];
            let mut input = static_shape([1, 2, 16]);
            let mut output = static_shape([1, 2, 8]);
            input[1] = Dim::Symbolic(SymbolId(1));
            output[1] = Dim::Symbolic(SymbolId(2));
            g.value_mut(x).set_shape(input);
            g.value_mut(y).set_shape(output);
            assert!(standalone_graph_op(&g, g.node(NodeId(0))));
            g.value_mut(y).set_shape(static_shape([1, 2, 8]));
            g.value_mut(x).set_shape(static_shape([1, 2, 17]));
            assert!(!standalone_graph_op(&g, g.node(NodeId(0))));
        }
    }

    #[test]
    fn half_projection_checks_attributes_and_geometry() {
        let mut g = graph(DataType::Float16, 3, 8, 16, true, true);
        assert!(admits_source(&g));
        assert!(admits_default_whole_partition(&g, true));
        g.node_mut(NodeId(0))
            .attributes_mut()
            .insert("alpha".into(), Attribute::Float(0.5));
        assert!(!admits_source(&g));
        g.node_mut(NodeId(0)).attributes_mut().remove("alpha");
        g.set_opset_import("", 28);
        assert!(!admits_source(&g));
        g.set_opset_import("", 29);
        g.node_mut(NodeId(0)).attributes_mut().clear();
        assert!(!admits_source(&g));
    }

    #[test]
    #[ignore = "requires the native Drift Metal backend"]
    fn metal_direct_half_projection() -> anyhow::Result<()> {
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select a Metal backend"))?;
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let bits = |x: f32| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(x).to_bits()
                } else {
                    half::bf16::from_f32(x).to_bits()
                }
            };
            for (rows, k, n, trans, bias) in [
                (1, 128, 32, true, false),
                (1, 65, 7, true, true),
                (3, 7, 5, true, true),
                (2, 9, 11, false, false),
                (37, 64, 40, true, true),
                (37, 64, 40, false, false),
                (8, 32, 24, false, true),
                (129, 128, 136, true, true),
                (191, 136, 184, false, true),
                (137, 192, 152, true, true),
                (65, 72, 56, true, false),
                (135, 136, 128, false, false),
            ] {
                let g = graph(dtype, rows, k, n, trans, bias);
                assert!(admits_source(&g));
                let mut kernel = prepare_graph_kernel(
                    Device::open_device(backend.primitive_api.clone(), 0)?,
                    &g,
                    crate::packed_codecs::PACKED_ROW_CHUNK_LIMIT,
                    &[],
                    None,
                )?;
                kernel.set_profile_constants(&[false, true, false])?;
                assert_eq!(kernel.is_mapped_slot[1], (n * k) % 2 == 0);
                let input = |i: usize| ((i * 7 % 13) as f32 - 6.) / 8.;
                let weight = |i: usize| ((i * 3 % 17) as f32 - 8.) / 8.;
                let offset = |i: usize| if bias { ((i % 7) as f32 - 3.) / 4. } else { 0. };
                let data = [
                    (0..rows * k).map(|i| bits(input(i))).collect::<Vec<_>>(),
                    (0..n * k).map(|i| bits(weight(i))).collect(),
                    (0..n).map(|i| bits(offset(i))).collect(),
                ];
                let layouts = g
                    .inputs()
                    .iter()
                    .map(|id| {
                        let shape = logical_shape(&g, *id).unwrap();
                        let strides = compute_contiguous_strides(&shape).unwrap();
                        (shape, strides)
                    })
                    .collect::<Vec<_>>();
                let feeds = layouts
                    .iter()
                    .zip(&data)
                    .map(|((shape, strides), d)| {
                        TensorView::new(
                            DevicePtr(d.as_ptr().cast()),
                            dtype,
                            shape,
                            strides,
                            DeviceId::cpu(),
                        )
                    })
                    .collect::<Vec<_>>();
                let mut out = vec![0xdead_u16; rows * n + 1];
                kernel.execute(
                    &feeds,
                    &mut [TensorMut::new(
                        DevicePtrMut(out.as_mut_ptr().cast()),
                        dtype,
                        &[1, rows, n],
                        &[(rows * n) as i64, n as i64, 1],
                        DeviceId::cpu(),
                    )],
                )?;
                let port = kernel
                    .bindings
                    .iter()
                    .position(|(slot, _)| *slot == 1)
                    .unwrap();
                assert!(kernel.execution.lock().unwrap().resident[port]);
                for (i, &actual) in out[..rows * n].iter().enumerate() {
                    let (r, c) = (i / n, i % n);
                    let expected = (0..k)
                        .map(|d| {
                            input(r * k + d) * weight(if trans { c * k + d } else { d * n + c })
                        })
                        .sum::<f32>()
                        + offset(c);
                    assert_eq!(
                        actual,
                        bits(expected),
                        "{dtype:?} {rows}x{k}x{n} trans={trans} index={i} expected={expected}"
                    );
                }
                assert_eq!(out[rows * n], 0xdead);
            }
        }
        Ok(())
    }
}
