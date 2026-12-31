//! FP32 grouped spatial normalization with a fused spatial affine epilogue.
use super::*;

// A complete float4 must never straddle channels. Leave small groups
// on the ordinary path to avoid compiling a separate spatial shader.
pub(super) fn aligned([_, _, _, width]: [i32; 4], [_, _, _, size]: [i32; 4]) -> bool {
    width % 4 == 0 && size >= 1024
}

pub(super) struct Activation {
    pub(super) id: NodeId,
    pub(super) output: ValueId,
    pub(super) alpha: f32,
}

fn swish(graph: &Graph, mid: ValueId) -> Option<Activation> {
    let [(id, 0)] = graph.uses(mid)[..] else {
        return None;
    };
    let node = graph.node(id);
    if graph.value(mid).is_graph_output()
        || !graph.captured_inputs_by_node().is_empty()
        || node.has_runtime_artifact()
        || !node.overload.is_empty()
    {
        return None;
    }
    let alpha = crate::elementwise::swish_alpha(node, graph.effective_opset(node)?)?;
    let output = node.outputs()[0]?;
    (graph.value(mid).dtype() == DataType::Float32
        && graph.value(output).dtype() == DataType::Float32
        && logical_shape(graph, output).ok()? == logical_shape(graph, mid).ok()?)
    .then_some(Activation { id, output, alpha })
}

// Only a private, aligned spatial affine epilogue warrants starting a
// whole partition for a normalization without another compute anchor.
pub(super) fn spatial_candidate(graph: &Graph, node: &Node) -> Option<Activation> {
    if node.op_type != "GroupNormalization"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
    {
        return None;
    }
    let version = graph.effective_opset(node)?;
    graph_channel_norm(graph, node, version)?;
    let ([Some(input), Some(gain), Some(bias)], [Some(output)]) = (node.inputs(), node.outputs())
    else {
        return None;
    };
    let activation = swish(graph, *output)?;
    let shape = logical_shape(graph, *input).ok()?;
    if shape.len() != 4 || shape != logical_shape(graph, *output).ok()? {
        return None;
    }
    let shapes = [
        shape,
        logical_shape(graph, *gain).ok()?,
        logical_shape(graph, *bias).ok()?,
    ];
    let matrix = crate::region::Normalization::new(node, version, &shapes)?.group_matrix()?;
    aligned(tensor(graph, *input).ok()?.shape(), matrix).then_some(activation)
}

pub(super) fn lower(
    graph: &Graph,
    node: &Node,
    builder: &mut Builder,
    [x, scale, bias]: [&Value; 3],
    (eps, replay): (f32, Option<f32>),
    subgroup: bool,
    admit: impl FnMut(&Activation) -> bool,
) -> Result<(Value, Option<Activation>)> {
    let ([Some(input), Some(gain), Some(offset)], [Some(output)]) = (node.inputs(), node.outputs())
    else {
        return Err(unsupported(
            node,
            "expected input, scale, bias and one normalized output",
        ));
    };
    let version = graph.effective_opset(node).unwrap_or(0);
    let first = logical_shape(graph, *input)?;
    let rank = first.len();
    let channels = first[1];
    if logical_shape(graph, *output)? != first
        || logical_shape(graph, *gain)? != [channels]
        || logical_shape(graph, *offset)? != [channels]
    {
        return Err(unsupported(
            node,
            "channel normalization requires matching output and per-channel scale and bias",
        ));
    }
    // The wire format right-aligns logical axes. Keep N and C,
    // reducing every axis after C (including the last lane).
    let channel_axis = 4 - rank + 1;
    let mut affine = [1; 4];
    affine[channel_axis] = x.shape()[channel_axis];
    let mask = (0b1111 << (channel_axis + 1)) & 0b1111;
    let normed = if node.op_type == "GroupNormalization" {
        // Normalize a contiguous row per (batch, group), then
        // restore logical channels before the per-channel affine.
        let shapes = [first.clone(), vec![channels], vec![channels]];
        let matrix = crate::region::Normalization::new(node, version, &shapes)
            .and_then(|spec| spec.group_matrix())
            .ok_or_else(|| unsupported(node, "invalid grouped normalization geometry"))?;
        let rows = builder.reshape(x, matrix)?;
        if subgroup && rank == 4 && aligned(x.shape(), matrix) {
            let (std, mean) =
                if builder.supports_x_workgroup(256)? && builder.max_workgroup_bytes()? >= 4096 {
                    let (mean, var) = spatial_statistics(builder, &rows)?;
                    (standard_deviation(builder, &var, eps)?, mean)
                } else {
                    let (_, std, mean) =
                        centered_statistics(builder, &rows, 0b1000, eps, CenteredNorm::Group)?;
                    (std, mean)
                };
            let inverse = reciprocal(builder, &std)?;
            let fused = replay
                .is_none()
                .then(|| swish(graph, *output))
                .flatten()
                .filter(admit);
            let value = emit(
                builder,
                x.shape(),
                [&rows, &mean],
                &inverse,
                scale,
                bias,
                replay.or_else(|| fused.as_ref().map(|a| a.alpha)),
            )?;
            return Ok((value, fused));
        }
        let (centered, std, _) =
            centered_statistics(builder, &rows, 0b1000, eps, CenteredNorm::Group)?;
        let inverse = reciprocal(builder, &std)?;
        let normalized = builder.binary(Binary::Mul, &centered, &inverse)?;
        builder.reshape(&normalized, x.shape())?
    } else {
        normalize_centered(builder, x, mask, eps, CenteredNorm::Instance)?
    };
    if replay.is_some() {
        return Err(unsupported(
            node,
            "GroupSwish needs aligned subgroup normalization",
        ));
    }
    let scale = builder.reshape(scale, affine)?;
    let bias = builder.reshape(bias, affine)?;
    let scaled = builder.binary(Binary::Mul, &normed, &scale)?;
    Ok((builder.binary(Binary::Add, &scaled, &bias)?, None))
}

// Match RegionProgram::normalize_rows, including rounding the inverse
// before multiplication on deep residual paths.
fn reciprocal(builder: &mut Builder, std: &Value) -> Result<Value> {
    let one = builder.constant(Tensor::new([1; 4], Scalar::F32)?, &1f32.to_le_bytes())?;
    let one = expand_wire(builder, &one, std.shape())?;
    builder.binary(Binary::Div, &one, std)
}

// The native channel mean uses 256 lanes for rows with at least 1024
// elements. Reproduce its four-way reduction tree and two scaling points
// while computing the squared differences in registers. Keep the native
// mean itself so its rounding is identical even at large offsets.
fn spatial_statistics(builder: &mut Builder, rows: &Value) -> Result<(Value, Value)> {
    let [_, _, groups, size] = rows.shape();
    let mean = builder.reduce(crate::drift::builder::Reduction::Mean, rows, 0b1000)?;
    // Match the host-computed multiplier even for non-power-of-two rows.
    // A scalar port lets different row widths share the same pipeline.
    let factor = (256.0 / f64::from(size)) as f32;
    let scale = builder.constant(Tensor::new([1; 4], Scalar::F32)?, &factor.to_le_bytes())?;
    let output = Tensor::new([1, 1, groups, 1], Scalar::F32)?;
    let shader = r#"
MAIN_FUNCTION($0) {
  int row = ucl::GetGroupId<1>();
  int lane = ucl::GetLocalId<0>();
  threadgroup float4 sums[256];
  float4 total = float4(0.0f);
  float center = args.avg.Read(row, 0, 0, 0).x;
  for (int i = lane; i < args.src.Slices(); i += 256) {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    float4 d = args.src.Read(row, 0, i, 0) - center;
    total += d * d;
  }
  sums[lane] = total * args.scale.Read(0, 0, 0, 0).x;
  ucl::SyncThreads<WorkGroup, Local>();
  #pragma unroll
  for (int stride = 1; stride <= 4; stride *= 4) {
    if (lane < 64 / stride) {
      int base = lane * stride * 4;
      sums[base] = sums[base] + sums[base + stride]
                   + sums[base + 2 * stride] + sums[base + 3 * stride];
    }
    ucl::SyncThreads<WorkGroup, Local>();
  }
  if (lane != 0) return;
  float4 sum = sums[0];
  #pragma unroll
  for (int i = 16; i < 256; i += 16) sum += sums[i];
  sum *= 1.0f / 256.0f;
  sum.x += sum.y;
  sum.x += sum.z;
  sum.x += sum.w;
  args.variance.Write(sum, row, 0, 0, 0);
}
"#;
    // SAFETY: each workgroup owns one complete row. All lanes reach every barrier.
    let values = unsafe {
        builder.shader(
            shader,
            &[(c"src", rows), (c"avg", &mean), (c"scale", &scale)],
            &[(c"variance", output)],
            Some([256, groups as u32, 1]),
            Some([256, 1, 1]),
        )?
    };
    Ok((mean, values[0].clone()))
}

fn emit(
    builder: &mut Builder,
    shape: [i32; 4],
    [rows, mean]: [&Value; 2],
    inverse: &Value,
    scale: &Value,
    bias: &Value,
    swish: Option<f32>,
) -> Result<Value> {
    let [batch, channels, height, width] = shape;
    let slices = width / 4;

    // Reuse the affine pipeline across spatial extents and group counts.
    // NCHW maps to the output's B,H,W,C axes. The grouped input has
    // one W coordinate per (batch, group) and complete float4 slices.
    // Keep each FP32 rounding point through the channel affine. Even
    // a single contraction here can change later low-precision inputs.
    let activation = swish.map(float_swish).unwrap_or_default();
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  int plane = ucl::GetGlobalId<2>();
  int slices = args.output.Slices();
  int height = args.output.Width();
  int channels = args.output.Height();
  int planes = args.output.Batch() * channels;
  if (s >= slices || y >= height || plane >= planes) return;
  int b = plane / channels;
  int c = plane % channels;
  int per_group = planes / args.src.Width();
  int row = plane / per_group;
  int idx = ((plane % per_group) * height + y) * slices + s;
  float v = args.inverse.Read(row, 0, 0, 0).x;
  float gain = args.gain.Read(0,0,c/4,0)[c%4];
  float bias = args.bias.Read(0,0,c/4,0)[c%4];
  float4 result;
  {{
    #pragma clang fp reassociate(off)
    #pragma clang fp contract(off)
    float4 centered = args.src.Read(row, 0, idx, 0) - args.avg.Read(row, 0, 0, 0).x;
    float4 z = centered * v;
    result = z * gain + bias;
  }}
  {activation}
  args.output.Write(result, y, c, s, b);
}}
"#
    );
    // SAFETY: one vector per input coordinate. The checked ONNX group
    // geometry partitions each batch evenly and both affine ports span C.
    Ok(unsafe {
        builder.shader(
            &shader,
            &[
                (c"src", rows),
                (c"avg", mean),
                (c"inverse", inverse),
                (c"gain", scale),
                (c"bias", bias),
            ],
            &[(c"output", Tensor::new(shape, Scalar::F32)?)],
            Some([slices as u32, height as u32, (batch * channels) as u32]),
            None,
        )?
    }[0]
    .clone())
}

#[cfg(test)]
pub(super) fn activated(shape: &[usize], alpha: f32) -> (Graph, ValueId) {
    let mut graph = group_graph(DataType::Float32, shape, 1e-5);
    let mid = graph.outputs()[0];
    let out = graph.create_value(
        DataType::Float32,
        nxrt_ir::static_shape(shape.iter().copied()),
    );
    let mut gate = Node::new(NodeId(1), "Swish", vec![Some(mid)], vec![out]);
    gate.attributes
        .insert("alpha".into(), nxrt_ir::Attribute::Float(alpha));
    graph.insert_node(gate);
    graph.set_outputs(vec![out]);
    (graph, mid)
}

#[test]
fn spatial_swish_requires_a_private_single_consumer() {
    let (mut graph, mid) = activated(&[2, 4, 16, 32], 0.75);
    assert!(admits_default_whole_partition(&graph, true));
    assert!(!admits_default_whole_partition(&graph, false));
    for shape in [[2, 4, 8, 8], [2, 4, 128, 9]] {
        assert!(!admits_default_whole_partition(
            &activated(&shape, 1.).0,
            true
        ));
    }
    let matched = swish(&graph, mid).unwrap();
    assert_eq!(matched.alpha, 0.75);
    assert_eq!(matched.output, graph.outputs()[0]);
    graph.add_output(mid);
    assert!(!admits_default_whole_partition(&graph, true));
    assert!(swish(&graph, mid).is_none());
    graph.set_outputs(vec![matched.output]);
    let other = graph.create_value(DataType::Float32, nxrt_ir::static_shape([2, 4, 16, 32]));
    graph.insert_node(Node::new(NodeId(2), "Relu", vec![Some(mid)], vec![other]));
    assert!(swish(&graph, mid).is_none());
}

#[test]
fn spatial_affine_requires_complete_channel_vectors() {
    assert!(aligned([2, 6, 43, 12], [1, 1, 6, 1032]));
    assert!(!aligned([2, 6, 64, 9], [1, 1, 6, 1152]));
    assert!(!aligned([2, 6, 8, 8], [1, 1, 6, 128]));
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_spatial_group_matches_unfused_rounding() -> anyhow::Result<()> {
    // The same logical rows in rank three take the unfused path.
    let gain = [1.3003, -0.701, 2.5011, 0.103];
    let bias = [-0.20013, 0.5007, 1.5001, 0.803];
    for (batch, h, w, groups) in [
        (2, 16, 32, 2),
        (2, 43, 12, 2),
        (2, 32, 64, 2),
        (2, 80, 128, 2),
        // Non-power-of-two multiplier and a partial final 256-lane pass.
        (2, 129, 260, 2),
        (1, 512, 512, 1),
        (1, 43, 12, 1),
        (2, 32, 64, 4),
    ] {
        let data: Vec<_> = (0..batch * 4 * h * w)
            .map(|i| {
                let offset = [8192., -8192., 1.25, -0.75][i / (2 * h * w)];
                offset + ((i * 37 % 251) as f32 - 125.) * 0.0071
            })
            .collect();
        for alpha in [None, Some(1.), Some(-0.75)] {
            let run = |shape: &[usize]| {
                let mut g = match alpha {
                    Some(alpha) => activated(shape, alpha).0,
                    None => group_graph(DataType::Float32, shape, 1e-5),
                };
                g.node_mut(NodeId(0))
                    .attributes_mut()
                    .insert("num_groups".into(), nxrt_ir::Attribute::Int(groups));
                #[cfg(all(feature = "fusion-ablation", target_os = "macos"))]
                let g = if alpha == Some(1.) && shape.len() == 4 {
                    crate::drift::graph::replay::bound(g, "GroupSwish")?
                } else {
                    g
                };
                run_static_metal(&g, &[&data, &gain, &bias])
            };
            let reference = run(&[batch, 4, h * w])?;
            let y = run(&[batch, 4, h, w])?;
            for (i, (actual, expected)) in y.iter().zip(reference).enumerate() {
                assert!(actual.is_finite());
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "{batch}x4x{h}x{w} groups={groups} {alpha:?} at {i}"
                );
            }
        }
    }
    Ok(())
}
