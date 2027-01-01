//! Convolution, filter layouts, pooling and spatial transformations.
use super::*;
pub(super) fn is_window_pool(node: &Node, version: u64) -> bool {
    node.is_default_domain()
        && matches!(node.op_type.as_str(), "MaxPool" | "AveragePool" | "LpPool")
        && (node.op_type != "LpPool" || version >= 18)
        && matches!(node.inputs(), [Some(_)])
        && matches!(node.outputs(), [Some(_)])
        && nxrt_ir::pooling::Window2d::parse(node).is_ok()
}

pub(super) fn packed_convolution(g: &Graph, n: &Node) -> bool {
    if n.op_type != "Conv"
        || !n.is_default_domain()
        || !n.overload.is_empty()
        || n.has_runtime_artifact()
    {
        return false;
    }
    let Some(x) = n.input_values().next() else {
        return false;
    };
    let dtype = g.value(x).dtype();
    if !matches!(dtype, DataType::Float16 | DataType::BFloat16)
        || !matches!(n.outputs(), [Some(y)] if g.value(*y).dtype() == dtype)
    {
        return false;
    }
    let Some(shapes) = n
        .input_values()
        .map(|id| g.value(id).tensor_shape().cloned())
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let dtypes = n
        .input_values()
        .map(|id| g.value(id).dtype())
        .collect::<Vec<_>>();
    crate::region::supports_packed_conv_source(
        n,
        g.effective_opset(n).unwrap_or(0),
        &shapes,
        &dtypes,
        crate::region::PackedSource::Graph,
    )
}

/// Whole-graph admission for FP32 convolution and transposed convolution.
pub(super) fn is_graph_conv_or_transpose(graph: &Graph, node: &Node) -> bool {
    if !node.is_default_domain()
        || !matches!(node.op_type.as_str(), "Conv" | "ConvTranspose")
        || !matches!(node.inputs().len(), 2 | 3)
        || node.outputs().len() != 1
    {
        return false;
    }
    let (Some(Some(x_id)), Some(Some(w_id)), Some(Some(y_id))) = (
        node.inputs().first(),
        node.inputs().get(1),
        node.outputs().first(),
    ) else {
        return false;
    };
    let (xv, wv, yv) = (graph.value(*x_id), graph.value(*w_id), graph.value(*y_id));
    if xv.dtype() != DataType::Float32
        || wv.dtype() != DataType::Float32
        || yv.dtype() != DataType::Float32
    {
        return false;
    }
    if let Some(Some(b_id)) = node.inputs().get(2)
        && graph.value(*b_id).dtype() != DataType::Float32
    {
        return false;
    }
    let (Some(xs), Some(ws), Some(ys)) = (xv.tensor_shape(), wv.tensor_shape(), yv.tensor_shape())
    else {
        return false;
    };
    let rank = xs.len();
    if ws.len() != rank || ys.len() != rank {
        return false;
    }
    let rank_ok = if node.op_type == "ConvTranspose" {
        matches!(rank, 3 | 4)
    } else {
        matches!(rank, 3..=5)
    };
    if !rank_ok {
        return false;
    }
    let group = node.attr("group").and_then(|a| a.as_int()).unwrap_or(1);
    if group < 1 || (node.op_type == "ConvTranspose" && group != 1) {
        return false;
    }
    if node
        .attr("auto_pad")
        .and_then(|a| a.as_str())
        .is_some_and(|s| s != "NOTSET")
    {
        return false;
    }
    if node.op_type == "ConvTranspose"
        && (node.attr("output_shape").is_some()
            || node
                .attr("dilations")
                .and_then(|a| a.as_ints())
                .is_some_and(|d| d.len() != rank - 2 || d.iter().any(|&v| v != 1)))
    {
        return false;
    }
    true
}

fn half_conv_cast_input(graph: &Graph, value: ValueId) -> Option<(ValueId, DataType)> {
    if graph.value(value).dtype() != DataType::Float32
        || nxrt_optimizer::selection::observable(graph, value)
    {
        return None;
    }
    let prod_id = graph.value(value).producer()?;
    let prod = graph.node(prod_id);
    if !prod.is_default_domain()
        || !crate::cast::is_f32_cast(prod, graph.effective_opset(prod)?)
        || !prod.overload.is_empty()
        || prod.has_runtime_artifact()
    {
        return None;
    }
    let ([Some(raw_id)], [Some(out_id)]) = (prod.inputs(), prod.outputs()) else {
        return None;
    };
    if *out_id != value {
        return None;
    }
    let raw_dtype = graph.value(*raw_id).dtype();
    if !matches!(raw_dtype, DataType::BFloat16 | DataType::Float16) {
        return None;
    }
    let raw_shape = logical_shape(graph, *raw_id).ok()?;
    let numel = nxrt_ir::checked_numel(&raw_shape)?;
    if raw_shape != logical_shape(graph, value).ok()? || numel == 0 || !numel.is_multiple_of(2) {
        return None;
    }
    Some((*raw_id, raw_dtype))
}

// A two-byte prefix aligns the binding. Round the port up by one
// int4 so the backend can use the original slab without repacking.
// Only the logical half elements are addressed by the filter shader.
pub(super) fn filter_window(
    range: &std::ops::Range<usize>,
    backing: usize,
) -> Option<std::ops::Range<usize>> {
    let start = range.start.checked_sub(2)?;
    let end = range.end.checked_add(14)?;
    (!range.is_empty()
        && start.is_multiple_of(4)
        && range.len().is_multiple_of(16)
        && end <= backing)
        .then_some(start..end)
}

pub(super) fn can_shift_filter(input: &TensorView<'_>) -> bool {
    if !matches!(input.dtype, DataType::Float16 | DataType::BFloat16) {
        return false;
    }
    let Some(backing) = input.mapped_source() else {
        return false;
    };
    imported_range(backing, input.data_ptr(), input.byte_size())
        .is_ok_and(|range| filter_window(&range, backing.len()).is_some())
}

pub(super) fn private_half_filter(graph: &Graph, id: ValueId) -> bool {
    let uses = graph.uses(id);
    if uses.is_empty() || graph.outputs().contains(&id) {
        return false;
    }
    uses.iter().all(|&(node, slot)| {
        let [Some(out)] = graph.node(node).outputs() else {
            return false;
        };
        slot == 0 && half_conv_weight_source(graph, *out).is_some_and(|(raw, _)| raw == id)
    })
}

// Cast elision must recognize the same filter after the source Conv
// has become a typed ResizeConv. Never infer a port from the name alone.
pub(super) fn float_conv_consumer(graph: &Graph, node: &Node) -> bool {
    if node.is_default_domain() {
        return node.op_type == "Conv" && is_graph_conv_or_transpose(graph, node);
    }
    if node.op_type != "ResizeConv" {
        return false;
    }
    let Some(fixed::Kernel::Spatial(op)) = fixed::select(graph, node) else {
        return false;
    };
    matches!(*op, fixed::spatial::Spatial::Conv { doubled: true, .. })
        && node.outputs()[0].is_some_and(|id| graph.value(id).dtype() == DataType::Float32)
}

fn half_conv_weight_source(graph: &Graph, value: ValueId) -> Option<(ValueId, DataType)> {
    let (raw_id, raw_dtype) = half_conv_cast_input(graph, value)?;
    let uses = graph.uses(value);
    if uses.is_empty() {
        return None;
    }
    let ok = uses.iter().all(|&(consumer_id, slot)| {
        let consumer = graph.node(consumer_id);
        slot == 1
            && float_conv_consumer(graph, consumer)
            && consumer.attr("group").and_then(|a| a.as_int()).unwrap_or(1) == 1
            && consumer
                .inputs()
                .first()
                .copied()
                .flatten()
                .and_then(|x_id| graph.value(x_id).tensor_shape())
                .is_some_and(|s| matches!(s.len(), 4..=5))
    });
    ok.then_some((raw_id, raw_dtype))
}

/// Identifies `Cast(BF16|FP16 -> F32)` outputs consumed exclusively as weight
/// or bias operands of rank-4/5 ungrouped `Conv` nodes so whole-graph lowering
/// binds the raw half-precision port directly into `try_emit_flat_conv3d`.
/// Bias casts are only elided when every consumer Conv actually fuses its weight.
fn half_conv_source(graph: &Graph, value: ValueId) -> Option<(ValueId, DataType)> {
    if let Some(found) = half_conv_weight_source(graph, value) {
        return Some(found);
    }
    let (raw_id, raw_dtype) = half_conv_cast_input(graph, value)?;
    let uses = graph.uses(value);
    if uses.is_empty() {
        return None;
    }
    let ok = uses.iter().all(|&(consumer_id, slot)| {
        let consumer = graph.node(consumer_id);
        if !float_conv_consumer(graph, consumer)
            || consumer.attr("group").and_then(|a| a.as_int()).unwrap_or(1) != 1
            || !matches!(slot, 1 | 2)
        {
            return false;
        }
        let Some(Some(x_id)) = consumer.inputs().first() else {
            return false;
        };
        if !graph
            .value(*x_id)
            .tensor_shape()
            .is_some_and(|s| matches!(s.len(), 4..=5))
        {
            return false;
        }
        if slot == 2 {
            // Bias can remain half only when the Conv weight itself actually fuses.
            consumer
                .inputs()
                .get(1)
                .copied()
                .flatten()
                .and_then(|w_id| half_conv_weight_source(graph, w_id))
                .is_some()
        } else {
            true
        }
    });
    ok.then_some((raw_id, raw_dtype))
}

pub(super) fn half_conv_weight_casts(graph: &Graph) -> HashMap<ValueId, ValueId> {
    let mut casts = HashMap::new();
    for node in graph.nodes().values() {
        if !float_conv_consumer(graph, node) {
            continue;
        }
        for slot in [1usize, 2usize] {
            if let Some(Some(id)) = node.inputs().get(slot)
                && let Some((raw_id, _)) = half_conv_source(graph, *id)
            {
                casts.insert(*id, raw_id);
            }
        }
    }
    casts
}

/// Each group reads adjacent output columns from the original K x N buffer.
/// A second pass reduces contiguous groups of 64 rows.
pub(super) fn flat_projection(
    builder: &mut Builder,
    a: &Value,
    bank: &Value,
    target: Tensor,
) -> Result<Value> {
    let inner = a.shape()[3];
    let cols = target.shape()[3];
    let tiles = inner / 64;
    let partial = Tensor::new([1, 1, tiles, cols], Scalar::F32)?;
    let source = r#"
MAIN_FUNCTION($0) {
   int col=ucl::GetGlobalId<0>();
   int tile=ucl::GetGlobalId<1>();
   int pitch=args.output.Slices();
   if(col>=pitch || tile>=args.output.Width()) return;
   float4 sum=ucl::Init<float4>(0.0f);
   for(int j=0;j<16;++j) {
     int i=tile*16+j;
     float4 x=args.x.Read(0,0,i,0);
     int offset=4*i*pitch+col;
     sum+=x.x*args.w.Read(0,0,offset,0);
     sum+=x.y*args.w.Read(0,0,offset+pitch,0);
     sum+=x.z*args.w.Read(0,0,offset+2*pitch,0);
     sum+=x.w*args.w.Read(0,0,offset+3*pitch,0);
   }
   args.output.Write(sum,tile,0,col,0);
}
"#;
    let reduce = r#"
MAIN_FUNCTION($0) {
   int lane=ucl::GetGlobalId<0>(),col=ucl::GetGlobalId<1>();
   if(col>=args.output.Slices()) return;
   float4 sum=ucl::Init<float4>(0.0f);
   for(int k=lane;k<args.partials.Width();k+=32) sum+=args.partials.Read(k,0,col,0);
   sum.x=ucl::SubGroupReduceAdd(sum.x);
   sum.y=ucl::SubGroupReduceAdd(sum.y);
   sum.z=ucl::SubGroupReduceAdd(sum.z);
   sum.w=ucl::SubGroupReduceAdd(sum.w);
   if(lane==0) args.output.Write(sum,0,0,col,0);
}
"#;
    // SAFETY: K is divisible by 64 and N by 128. Each tile reads exactly
    // 64 rows of N weights. Reduction has one 32-lane group per output slice.
    unsafe {
        let p = builder.shader(
            source,
            &[(c"x", a), (c"w", bank)],
            &[(c"output", partial)],
            Some([cols as u32 / 4, tiles as u32, 1]),
            Some([32, 1, 1]),
        )?;
        let out = builder.shader(
            reduce,
            &[(c"partials", &p[0])],
            &[(c"output", target)],
            Some([32, cols as u32 / 4, 1]),
            Some([32, 1, 1]),
        )?;
        Ok(out[0].clone())
    }
}

pub(super) fn emit_graph_conv_or_transpose(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    subgroup: bool,
) -> Result<Value> {
    let x_shape = logical_shape(graph, node.inputs()[0].unwrap())?;
    match x_shape.len() {
        3 | 4 if node.op_type == "ConvTranspose" && (x_shape.len() == 4 || x_shape[0] > 1) => {
            emit_transpose_patches(graph, builder, node, inputs, output, false, i32::MAX)
        }
        3 => emit_graph_conv1d_or_transpose(graph, builder, node, inputs, output, subgroup),
        4 | 5 if node.op_type == "Conv" => {
            emit_spatial_conv(graph, builder, node, inputs, output, subgroup)
        }
        _ => Err(unsupported(node, "unsupported Conv rank")),
    }
}

// A full tile exchanges the four width lanes of four input channels for
// four channel vectors. Flatten the spatial axes as we write the GEMM input.
fn patch_input_matrix(
    builder: &mut Builder,
    x: &Value,
    [batch, ic, ih, iw]: [i32; 4],
) -> Result<Value> {
    if x.shape() != [batch, ic, ih, iw] || ic % 4 != 0 || iw % 4 != 0 {
        let x = builder.reshape(x, [1, batch, ic, ih * iw])?;
        return builder.transpose(&x, [0, 1, 3, 2]);
    }
    let target = Tensor::new([1, batch, ih * iw, ic], Scalar::F32)?;
    let source = r#"
MAIN_FUNCTION($0) {
  int s = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  int z = ucl::GetGlobalId<2>();
  int b = z / args.output.Slices();
  int c = z % args.output.Slices();
  if (s >= args.src.Slices() || y >= args.src.Width() || b >= args.output.Height()) return;
  float4 r0 = args.src.Read(y, 4*c, s, b);
  float4 r1 = args.src.Read(y, 4*c+1, s, b);
  float4 r2 = args.src.Read(y, 4*c+2, s, b);
  float4 r3 = args.src.Read(y, 4*c+3, s, b);
  int offset = 4*(y*args.src.Slices()+s);
  for (int i=0; i<4; ++i) {
    float4 v;
    v.x = r0[i]; v.y = r1[i]; v.z = r2[i]; v.w = r3[i];
    args.output.Write(v, offset+i, b, c, 0);
  }
}
"#;
    // SAFETY: both vectorized axes are multiples of four. Each (s,y,z)
    // owns four unique spatial positions in a single batch and channel slice.
    let result = unsafe {
        builder.shader(
            source,
            &[(c"src", x)],
            &[(c"output", target)],
            Some([(iw / 4) as u32, ih as u32, (batch * (ic / 4)) as u32]),
            None,
        )
    }?;
    Ok(result[0].clone())
}

// Each output channel owns one independent kernel footprint per input
// position. Balance the tiles so the final GEMM is not a tiny remainder.
fn transpose_patch_channels(positions: i32, taps: i32, channels: i32) -> Option<i32> {
    let limit = i32::MAX / positions / taps;
    if limit == 0 {
        return None;
    }
    let tiles = 1 + (channels - 1) / limit;
    Some(1 + (channels - 1) / tiles)
}

#[test]
fn transpose_patch_tiles_keep_whole_channels_and_bound_gemm_indices() {
    assert_eq!(temporal_patch_limit(64, 33, 32, 15625), Some(32));
    assert_eq!(temporal_patch_limit(63, 33, 32, 15625), None);
    assert_eq!(temporal_patch_limit(128, 65, 4, 4_000_000), None);
    assert_eq!(temporal_patch_limit(128, 1, 4, 4_000_001), None);
    assert_eq!(transpose_patch_channels(2 * 1024 * 512, 12, 256), Some(128));
    assert_eq!(transpose_patch_channels(2 * 512 * 512, 12, 256), Some(256));
    assert_eq!(transpose_patch_channels(i32::MAX, 2, 1), None);
    for channels in [1, 17, 257, i32::MAX] {
        let tile = transpose_patch_channels(1 << 20, 12, channels).unwrap();
        assert!((1..=channels).contains(&tile));
        assert!(tile.checked_mul(12 << 20).is_some());
    }
}

/// Form patches using the original filter storage. IOHW multiplies on the
/// right, OHWI on the left. Both share the filter across all images.
pub(super) fn emit_transpose_patches(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    ohwi: bool,
    channel_limit: i32,
) -> Result<Value> {
    let [x, w, rest @ ..] = inputs else {
        return Err(unsupported(node, "ConvTranspose needs data and filters"));
    };
    let dims = |id| -> Result<[i32; 4]> {
        let s = logical_shape(graph, id)?;
        let d = match *s.as_slice() {
            [a, b, c] => [a, b, 1, c],
            [a, b, c, d] => [a, b, c, d],
            _ => return Err(unsupported(node, "ConvTranspose expects rank 3 or 4")),
        };
        if d.contains(&0)
            || d.into_iter()
                .try_fold(1usize, usize::checked_mul)
                .is_none_or(|n| n > i32::MAX as usize)
        {
            return Err(unsupported(
                node,
                "ConvTranspose requires nonempty i32-indexable tensors",
            ));
        }
        Ok(d.map(|v| v as i32))
    };
    let [batch, ic, ih, iw] = dims(node.inputs()[0].unwrap())?;
    let weight = dims(node.inputs()[1].unwrap())?;
    let [wc, oc, kh, kw] = if ohwi {
        let [oc, kh, kw, wc] = weight;
        [wc, oc, kh, kw]
    } else {
        weight
    };
    let [ob, co, oh, ow] = dims(output)?;
    if batch != ob || ic != wc || co != oc {
        return Err(unsupported(node, "ConvTranspose batch or channel mismatch"));
    }
    let rank = logical_shape(graph, node.inputs()[0].unwrap())?.len() - 2;
    let attr = |name: &str, base: i64| -> Result<(i32, i32)> {
        let vals = node
            .attr(name)
            .and_then(|a| a.as_ints())
            .unwrap_or_default();
        let h = if rank == 2 {
            vals.first().copied().unwrap_or(base)
        } else {
            base
        };
        let w = vals.get(rank - 1).copied().unwrap_or(base);
        if h < base
            || w < base
            || h > i32::MAX as i64 - oh as i64
            || w > i32::MAX as i64 - ow as i64
        {
            return Err(unsupported(
                node,
                "ConvTranspose invalid strides or padding",
            ));
        }
        Ok((h as i32, w as i32))
    };
    let (sh, sw) = attr("strides", 1)?;
    let (pt, pl) = attr("pads", 0)?;
    let width = oc * kh * kw;
    let tile = transpose_patch_channels(batch * ih * iw, kh * kw, oc).ok_or_else(|| {
        unsupported(
            node,
            "one ConvTranspose output channel exceeds i32 patch indexing",
        )
    })?;
    let tile = tile.min(channel_limit);
    // A disabled transpose fold already materialized the standard
    // filter. Only a selected private call can bind the pre-view data.
    let (input, filter) = if ohwi {
        // W[O*KH*KW,I] × X[I,B*H*W]. The common single-image case
        // needs only views. For larger batches interchange B and I once.
        let input = builder.reshape(x, [batch, ic, ih, iw])?;
        let input = if batch == 1 || ic == 1 {
            input
        } else {
            builder.transpose(&input, [1, 0, 2, 3])?
        };
        let input = builder.reshape(&input, [1, 1, ic, batch * ih * iw])?;
        let filter = builder.reshape(w, [1, 1, width, ic])?;
        (input, filter)
    } else {
        (
            patch_input_matrix(builder, x, [batch, ic, ih, iw])?,
            builder.reshape(w, [1, 1, ic, width])?,
        )
    };
    let bias = rest
        .first()
        .map(|b| builder.reshape(b, [1, 1, 1, oc]))
        .transpose()?;
    let mut parts = Vec::new();
    for start in (0..oc).step_by(tile as usize) {
        let oc = tile.min(oc - start);
        let lo = start * kh * kw;
        let hi = (start + oc) * kh * kw;
        let (patches, read_patch) = if ohwi {
            let rows = builder.slice(&filter, [0, 0, lo, 0], [1, 1, hi, ic], [1; 4])?;
            (
                builder.matmul(&rows, &input)?,
                format!(
                    "args.patches.Read(j,0,((b*{ih}+iy)*{iw}+ix)/4,0)[((b*{ih}+iy)*{iw}+ix)%4]"
                ),
            )
        } else {
            let cols = builder.slice(&filter, [0, 0, 0, lo], [1, 1, ic, hi], [1; 4])?;
            (
                builder.matmul(&input, &cols)?,
                format!("args.patches.Read(iy*{iw}+ix,b,j/4,0)[j%4]"),
            )
        };
        let mut args = vec![(c"patches", &patches)];
        let init = if let Some(b) = bias.as_ref() {
            args.push((c"bias", b));
            format!("args.bias.Read(0,0,(c+{start})/4,0)[(c+{start})%4]")
        } else {
            "0.0f".to_owned()
        };
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
 int s=ucl::GetGlobalId<0>(), y=ucl::GetGlobalId<1>(), bc=ucl::GetGlobalId<2>();
 if(s>=args.output.Slices() || y>={oh} || bc>={batch}*{oc}) return;
 int b=bc/{oc}, c=bc%{oc};
 float4 v=ucl::Init<float4>(0.0f);
 for(int lane=0;lane<4;++lane){{
   int x=4*s+lane;
   if(x>={ow}) continue;
   float sum={init};
   for(int ky=(y+{pt})%{sh};ky<{kh};ky+={sh}){{
     if(ky>y+{pt}) break;
     int iy=(y+{pt}-ky)/{sh};
     if(iy>={ih}) continue;
     for(int kx=(x+{pl})%{sw};kx<{kw};kx+={sw}){{
       if(kx>x+{pl}) break;
       int ix=(x+{pl}-kx)/{sw};
       if(ix>={iw}) continue;
       int j=(c*{kh}+ky)*{kw}+kx;
       sum+={read_patch};
     }}
   }}
   v[lane]=sum;
 }}
 args.output.Write(v,y,c,s,b);
}}
"#
        );
        // SAFETY: Each thread writes one unique NCHW vector. Bounds above guard
        // both spatial coordinates and j is bounded by oc * kh * kw.
        let out = unsafe {
            builder.shader(
                &shader,
                &args,
                &[(c"output", Tensor::new([batch, oc, oh, ow], Scalar::F32)?)],
                Some([(ow as u32).div_ceil(4), oh as u32, (batch * oc) as u32]),
                None,
            )
        }?;
        parts.push(out[0].clone());
    }
    let output = builder.concat(&parts, 1)?;
    if rank == 1 {
        builder.reshape(&output, [1, batch, oc, ow])
    } else {
        Ok(output)
    }
}

// Expand a filter immediately before use, so all spatial workgroups
// reuse aligned vector loads without retaining a padded copy per layer.
fn expand_filter_rows(builder: &mut Builder, w: &Value, layout: [i32; 4]) -> Result<Value> {
    let [oc, ic, rows, 3] = layout else {
        return Err(invalid("expected three filter taps"));
    };
    let count = oc
        .checked_mul(ic)
        .and_then(|x| x.checked_mul(rows))
        .ok_or_else(|| invalid("filter size overflow"))?;
    if count.checked_mul(3) != Some(w.shape()[3]) {
        return Err(invalid("filter row count mismatch"));
    }
    let source = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  int b = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || b >= args.output.Batch()) return;
  int i = (b * args.output.Height() + y) * args.output.Width() + x;
  device const float* w = reinterpret_cast<device const float*>(args.weights.GetHandle()) + i*3;
  float4 taps = float4(w[0], w[1], w[2], 0.0f);
  args.output.Write(taps, x, y, 0, b);
}
"#;
    // SAFETY: each thread reads one validated three-word row and writes
    // the corresponding padded vector at a unique OIHW coordinate.
    let out = unsafe {
        builder.shader(
            source,
            &[(c"weights", w)],
            &[(c"output", Tensor::new(layout, Scalar::F32)?)],
            Some([rows as u32, ic as u32, oc as u32]),
            None,
        )?
    };
    Ok(out[0].clone())
}

pub(super) fn emit_spatial_conv(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    subgroup: bool,
) -> Result<Value> {
    let result = if graph.value(output).dtype() == DataType::Float32 {
        try_emit_float_conv(
            graph,
            builder,
            node,
            inputs,
            output,
            subgroup,
            (false, false),
        )?
    } else {
        let shapes = node
            .input_values()
            .map(|v| logical_shape(graph, v))
            .collect::<Result<Vec<_>>>()?;
        crate::region::spatial::try_emit_packed_conv(
            builder,
            subgroup,
            node,
            graph.effective_opset(node).unwrap_or(0),
            inputs,
            &shapes,
            graph.value(output).dtype(),
            &logical_shape(graph, output)?,
            false,
        )?
    };
    result.ok_or_else(|| unsupported(node, "missing convolution program"))
}

pub(super) fn try_emit_float_conv(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    subgroup: bool,
    (doubled, ohwi): (bool, bool),
) -> Result<Option<Value>> {
    let (x, w, bias) = match inputs {
        [x, w] => (x, w, None),
        [x, w, b] => (x, w, Some(b)),
        _ => return Err(unsupported(node, "Conv expects 2 or 3 inputs")),
    };
    let x_id = node.inputs()[0].unwrap();
    let w_id = node.inputs()[1].unwrap();
    let b_id = node.inputs().get(2).copied().flatten();
    let mut x_shape = logical_shape(graph, x_id)?;
    if doubled {
        x_shape[2] *= 2;
        x_shape[3] *= 2;
    }
    let mut w_shape = logical_shape(graph, w_id)?;
    if ohwi {
        w_shape[1..].rotate_right(1);
    }
    let y_shape = logical_shape(graph, output)?;
    let spatial_rank = x_shape.len() - 2;
    let (batch, ic, id, ih, iw, oc, w_ic, kd, kh, kw, out_b, out_oc, od, oh, ow) =
        match (x_shape.as_slice(), w_shape.as_slice(), y_shape.as_slice()) {
            ([b, ic, ih, iw], [oc, wic, kh, kw], [ob, ooc, oh, ow]) => (
                *b, *ic, 1usize, *ih, *iw, *oc, *wic, 1usize, *kh, *kw, *ob, *ooc, 1usize, *oh, *ow,
            ),
            ([b, ic, id, ih, iw], [oc, wic, kd, kh, kw], [ob, ooc, od, oh, ow]) => (
                *b, *ic, *id, *ih, *iw, *oc, *wic, *kd, *kh, *kw, *ob, *ooc, *od, *oh, *ow,
            ),
            _ => return Err(unsupported(node, "Conv expects rank 4 or 5 tensors")),
        };
    let group = usize::try_from(node.attr("group").and_then(|a| a.as_int()).unwrap_or(1))
        .ok()
        .filter(|&g| g >= 1)
        .ok_or_else(|| unsupported(node, "Conv invalid group"))?;
    if batch == 0
        || out_b != batch
        || ic == 0
        || !ic.is_multiple_of(group)
        || w_ic != ic / group
        || oc == 0
        || !oc.is_multiple_of(group)
        || out_oc != oc
        || id == 0
        || ih == 0
        || iw == 0
        || kd == 0
        || kh == 0
        || kw == 0
        || od == 0
        || oh == 0
        || ow == 0
    {
        return Err(unsupported(node, "Conv dimension mismatch or empty tensor"));
    }
    let read_spatial = |name: &str, default: i64| -> Result<[i32; 3]> {
        let vals = node
            .attr(name)
            .and_then(|a| a.as_ints())
            .map(|v| v.to_vec())
            .unwrap_or_else(|| vec![default; spatial_rank]);
        if vals.len() != spatial_rank {
            return Err(unsupported(node, format!("Conv invalid {name} length")));
        }
        let to_i32 = |v: i64| {
            i32::try_from(v)
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| unsupported(node, format!("Conv invalid {name}")))
        };
        if spatial_rank == 2 {
            Ok([1, to_i32(vals[0])?, to_i32(vals[1])?])
        } else {
            Ok([to_i32(vals[0])?, to_i32(vals[1])?, to_i32(vals[2])?])
        }
    };
    let strides = read_spatial("strides", 1)?;
    let dilations = read_spatial("dilations", 1)?;
    let pads_raw = node
        .attr("pads")
        .and_then(|a| a.as_ints())
        .map(|v| v.to_vec())
        .unwrap_or_else(|| vec![0; spatial_rank * 2]);
    if pads_raw.len() != spatial_rank * 2 {
        return Err(unsupported(node, "Conv invalid pads length"));
    }
    let pad_i32 = |v: i64| {
        i32::try_from(v)
            .ok()
            .filter(|&n| n >= 0)
            .ok_or_else(|| unsupported(node, "Conv negative pad"))
    };
    let (pads_before, pads_after) = if spatial_rank == 2 {
        (
            [0, pad_i32(pads_raw[0])?, pad_i32(pads_raw[1])?],
            [0, pad_i32(pads_raw[2])?, pad_i32(pads_raw[3])?],
        )
    } else {
        (
            [
                pad_i32(pads_raw[0])?,
                pad_i32(pads_raw[1])?,
                pad_i32(pads_raw[2])?,
            ],
            [
                pad_i32(pads_raw[3])?,
                pad_i32(pads_raw[4])?,
                pad_i32(pads_raw[5])?,
            ],
        )
    };
    let in_dhw = [
        i32::try_from(id).map_err(|_| unsupported(node, "Conv id overflow"))?,
        i32::try_from(ih).map_err(|_| unsupported(node, "Conv ih overflow"))?,
        i32::try_from(iw).map_err(|_| unsupported(node, "Conv iw overflow"))?,
    ];
    let k_dhw = [
        i32::try_from(kd).map_err(|_| unsupported(node, "Conv kd overflow"))?,
        i32::try_from(kh).map_err(|_| unsupported(node, "Conv kh overflow"))?,
        i32::try_from(kw).map_err(|_| unsupported(node, "Conv kw overflow"))?,
    ];
    let out_dhw = [
        i32::try_from(od).map_err(|_| unsupported(node, "Conv od overflow"))?,
        i32::try_from(oh).map_err(|_| unsupported(node, "Conv oh overflow"))?,
        i32::try_from(ow).map_err(|_| unsupported(node, "Conv ow overflow"))?,
    ];
    for d in 0..3 {
        let eff_k = (k_dhw[d] as i64 - 1) * dilations[d] as i64 + 1;
        let numer = in_dhw[d] as i64 + pads_before[d] as i64 + pads_after[d] as i64 - eff_k;
        if numer < 0 || numer / strides[d] as i64 + 1 != out_dhw[d] as i64 {
            return Err(unsupported(node, "Conv output shape mismatch"));
        }
    }
    let b_i32 = i32::try_from(batch).map_err(|_| unsupported(node, "Conv batch overflow"))?;
    let ic_i32 = i32::try_from(ic).map_err(|_| unsupported(node, "Conv ic overflow"))?;
    let oc_i32 = i32::try_from(oc).map_err(|_| unsupported(node, "Conv oc overflow"))?;
    let id_ih = in_dhw[0]
        .checked_mul(in_dhw[1])
        .ok_or_else(|| unsupported(node, "Conv id*ih overflow"))?;
    let input_shape = if doubled {
        [b_i32, ic_i32, id_ih / 2, in_dhw[2] / 2]
    } else {
        [b_i32, ic_i32, id_ih, in_dhw[2]]
    };
    let x_4d = builder.reshape(x, input_shape)?;

    // Never infer the physical layout from a candidate that selection
    // may have rejected or disabled.
    let dense =
        !ohwi && dense_filter_port(graph, w_id).is_some_and(|port| port.shape() == w.shape());
    let flat_dtype = half_conv_source(graph, w_id)
        .map(|(_, dtype)| dtype)
        .or_else(|| dense.then_some(DataType::Float32));
    let b_4d = if let Some((b_val, bid)) = bias.zip(b_id) {
        if matches!(flat_dtype, Some(DataType::Float16 | DataType::BFloat16))
            && let Some((_, dtype)) = half_conv_source(graph, bid)
        {
            Some((b_val.clone(), dtype))
        } else {
            Some((
                builder.reshape(b_val, [1, oc_i32, 1, 1])?,
                DataType::Float32,
            ))
        }
    } else {
        None
    };
    let flat = if let Some(w_dtype) = flat_dtype {
        let bias_ref = b_4d.as_ref().map(|(v, dt)| (v, *dt));
        crate::region::spatial::try_emit_flat_conv3d(
            builder,
            subgroup,
            &x_4d,
            w,
            bias_ref,
            w_dtype,
            in_dhw,
            k_dhw,
            out_dhw,
            strides,
            dilations,
            pads_before,
            oc_i32,
            doubled,
        )?
    } else {
        None
    };
    let conv_out = if let Some(out) = flat {
        out
    } else if doubled {
        return Ok(None);
    } else {
        let kd_kh = k_dhw[0]
            .checked_mul(k_dhw[1])
            .ok_or_else(|| unsupported(node, "Conv kd*kh overflow"))?;
        let w_ic_i32 = i32::try_from(w_ic).map_err(|_| unsupported(node, "Conv w_ic overflow"))?;
        let group_i32 =
            i32::try_from(group).map_err(|_| unsupported(node, "Conv group overflow"))?;
        let layout = if ohwi {
            [oc_i32, kd_kh, k_dhw[2], w_ic_i32]
        } else {
            [oc_i32, w_ic_i32, kd_kh, k_dhw[2]]
        };
        let w_4d = if dense {
            expand_filter_rows(builder, w, layout)?
        } else {
            builder.reshape(w, layout)?
        };
        crate::region::spatial::emit_graph_conv3d(
            builder,
            subgroup,
            &x_4d,
            &w_4d,
            b_4d.as_ref().map(|(v, _)| v),
            in_dhw,
            k_dhw,
            out_dhw,
            strides,
            dilations,
            pads_before,
            group_i32,
            ohwi,
        )?
    };
    let target = tensor(graph, output)?.shape();
    if conv_out.shape() == target {
        Ok(Some(conv_out))
    } else {
        builder.reshape(&conv_out, target).map(Some)
    }
}

fn constant_f32_vec(graph: &Graph, node: &Node, slot: usize) -> Result<Vec<f32>> {
    let id = node.inputs().get(slot).copied().flatten().ok_or_else(|| {
        unsupported(
            node,
            format!("input slot {slot} requires a constant 1D FP32 parameter"),
        )
    })?;
    if let Some(WeightRef::Inline(tensor)) = graph.initializers().get(&id)
        && graph.is_constant_initializer(id)
    {
        if tensor.dtype != DataType::Float32
            || tensor.dims.len() != 1
            || tensor.checked_expected_bytes() != Some(tensor.data.len())
        {
            return Err(unsupported(
                node,
                format!("input slot {slot} has invalid FP32 parameter storage"),
            ));
        }
        return nxrt_ir::read_vec_le::<f32>(&tensor.data).map_err(|error| unsupported(node, error));
    }
    if let Some(producer_id) = graph.value(id).producer() {
        let producer = graph.node(producer_id);
        if producer.is_default_domain() && producer.op_type == "Constant" {
            if let Some(nxrt_ir::Attribute::Tensor(tensor)) = producer.attr("value") {
                if tensor.dtype != DataType::Float32
                    || tensor.dims.len() != 1
                    || tensor.checked_expected_bytes() != Some(tensor.data.len())
                {
                    return Err(unsupported(
                        node,
                        format!("input slot {slot} has invalid Constant FP32 parameter storage"),
                    ));
                }
                return nxrt_ir::read_vec_le::<f32>(&tensor.data)
                    .map_err(|error| unsupported(node, error));
            }
            if let Some(nxrt_ir::Attribute::Floats(values)) = producer.attr("value_floats") {
                return Ok(values.clone());
            }
        }
    }
    Err(unsupported(
        node,
        format!("input slot {slot} requires a constant 1D FP32 parameter"),
    ))
}

pub(super) fn resize_axes(node: &Node, version: u64, rank: usize) -> Option<Vec<usize>> {
    match node.attr("axes") {
        None => Some((0..rank).collect()),
        Some(attr) if version >= 18 => {
            let axes = attr.as_ints()?;
            if axes.is_empty() {
                return None;
            }
            nxrt_ir::squeeze::normalize_axes(axes, rank).ok()
        }
        _ => None,
    }
}

pub(super) fn is_graph_resize(graph: &Graph, node: &Node) -> bool {
    if !node.is_default_domain()
        || node.op_type != "Resize"
        || !node.overload.is_empty()
        || node.has_runtime_artifact()
        || graph.effective_opset(node).unwrap_or(0) < 11
        || node.outputs().len() != 1
    {
        return false;
    }
    let (Some(Some(x_id)), Some(Some(y_id))) = (node.inputs().first(), node.outputs().first())
    else {
        return false;
    };
    if !matches!(
        graph.value(*x_id).dtype(),
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || graph.value(*y_id).dtype() != graph.value(*x_id).dtype()
    {
        return false;
    }
    if graph.value(*x_id).dtype() != DataType::Float32
        && (!cfg!(target_endian = "little")
            || !graph
                .value(*x_id)
                .tensor_shape()
                .is_some_and(|dims| (1..=4).contains(&dims.len())))
    {
        return false;
    }
    let mode = node
        .attr("mode")
        .and_then(|a| a.as_str())
        .unwrap_or("nearest");
    if mode == "linear" {
        let Some(dims) = graph.value(*x_id).tensor_shape() else {
            return false;
        };
        if !(1..=4).contains(&dims.len()) {
            return false;
        }
        let Some(axes) = resize_axes(node, graph.effective_opset(node).unwrap_or(0), dims.len())
        else {
            return false;
        };
        // A full-rank control vector can include the unchanged batch and channel axes.
        let leading = dims.len().saturating_sub(2);
        let spatial = if node.inputs().get(2).copied().flatten().is_some() {
            constant_f32_vec(graph, node, 2).is_ok_and(|scales| {
                scales.len() == axes.len()
                    && axes
                        .iter()
                        .zip(scales)
                        .all(|(&axis, s)| axis >= leading || s == 1.)
            })
        } else {
            constant_i64(graph, node, 3).is_ok_and(|sizes| {
                sizes.len() == axes.len()
                    && axes.iter().zip(sizes).all(|(&axis, n)| {
                        axis >= leading
                            || dims[axis]
                                .as_static()
                                .is_some_and(|dim| usize::try_from(n).ok() == Some(dim))
                    })
            })
        };
        if !spatial {
            return false;
        }
    } else if mode != "nearest" {
        return false;
    }
    let coord_mode = node
        .attr("coordinate_transformation_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("half_pixel");
    if !matches!(
        coord_mode,
        "asymmetric" | "half_pixel" | "pytorch_half_pixel" | "align_corners"
    ) {
        return false;
    }
    let nearest_mode = node
        .attr("nearest_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("round_prefer_floor");
    if !matches!(nearest_mode, "floor" | "ceil" | "round_prefer_floor") {
        return false;
    }
    if node.attr("axes").is_some()
        && !graph.value(*x_id).tensor_shape().is_some_and(|shape| {
            resize_axes(node, graph.effective_opset(node).unwrap_or(0), shape.len()).is_some()
        })
        || node
            .attr("keep_aspect_ratio_policy")
            .and_then(|a| a.as_str())
            .is_some_and(|s| s != "stretch")
        || node
            .attr("antialias")
            .and_then(|a| a.as_int())
            .is_some_and(|v| v != 0)
        || node
            .attr("exclude_outside")
            .and_then(|a| a.as_int())
            .is_some_and(|v| v != 0)
    {
        return false;
    }
    if node.attr("axes").is_some()
        && graph
            .value(*x_id)
            .tensor_shape()
            .is_some_and(|s| s.len() > 4)
    {
        let (Ok(input), Ok(output)) = (logical_shape(graph, *x_id), logical_shape(graph, *y_id))
        else {
            return false;
        };
        // Compact singleton axes only when they need no coordinate mapping.
        if input.len() != output.len()
            || retained_axes(&output).len() > 4
            || input.iter().zip(&output).any(|(&x, &y)| y == 1 && x != 1)
        {
            return false;
        }
    }
    let has_scales = node.inputs().get(2).copied().flatten().is_some();
    let has_sizes = node.inputs().get(3).copied().flatten().is_some();
    if !has_scales && !has_sizes {
        return false;
    }
    if has_scales && constant_f32_vec(graph, node, 2).is_err() {
        return false;
    }
    if has_sizes && !has_static_int64_param(graph, node, 3) {
        return false;
    }
    true
}

// Interpolate the two trailing logical dimensions. Both wire formats accumulate
// in FP32. Packed outputs round once, after all contributing taps are summed.
fn linear_resize_lane(dtype: DataType, row: &str, col: &str, [_, ih, iw, ic]: [i32; 4]) -> String {
    use crate::region::word_cast_shader::{
        PACK_BF16, PACK_F16, UNPACK_BF16, UNPACK_F16, half_bits,
    };
    let (read, write) = if dtype == DataType::Float32 {
        (
            "float sample_value = args.src.Read(r, oy, c / 4, ob)[c % 4];".to_owned(),
            "res[lane] = value;".to_owned(),
        )
    } else {
        let (unpack, pack) = if dtype == DataType::Float16 {
            (UNPACK_F16, PACK_F16)
        } else {
            (UNPACK_BF16, PACK_BF16)
        };
        (
            format!(
                "int src = ((ob * {ih} + oy) * {iw} + r) * {ic} + c;
            uint bits = {}; {unpack}
            float sample_value = as_type<float>(widened);",
                half_bits("src", "src")
            ),
            format!(
                "uint bits = as_type<uint>(value);
            uint exponent = (bits >> 23u) & 255u;
            uint fraction = bits & 0x7fffffu;
            {pack}
            result[lane / 2] |= as_type<int>(narrowed << ((lane & 1) * 16));"
            ),
        )
    };
    format!(
        r#"
    float row = clamp(float({row}), 0.0f, float({iw} - 1));
    float col = clamp(float({col}), 0.0f, float({ic} - 1));
    float fy = row - float(int(row));
    float fx = col - float(int(col));
    float value = 0.0f;
    for (int dy = 0; dy < 2; ++dy) {{
      int r = int(row) + dy;
      float wy = dy == 0 ? 1.0f - fy : fy;
      if (wy == 0.0f || r >= {iw}) continue;
      for (int dx = 0; dx < 2; ++dx) {{
        int c = int(col) + dx;
        float wx = dx == 0 ? 1.0f - fx : fx;
        if (wx == 0.0f || c >= {ic}) continue;
        {read}
        value += (wy * wx) * sample_value;
      }}
    }}
    {write}"#
    )
}

fn resize_scales(
    graph: &Graph,
    node: &Node,
    in_shape: &[usize],
    out_shape: &[usize],
) -> Result<Vec<f32>> {
    let axes = resize_axes(
        node,
        graph.effective_opset(node).unwrap_or(0),
        in_shape.len(),
    )
    .ok_or_else(|| unsupported(node, "invalid Resize axes"))?;
    // Controls follow the declared axis order, not sorted wire order.
    let mut scales = vec![1.0f32; in_shape.len()];
    if node.inputs().get(2).copied().flatten().is_some() {
        let raw = constant_f32_vec(graph, node, 2)?;
        if raw.len() != axes.len() || raw.iter().any(|&v| !v.is_finite() || v <= 0.) {
            return Err(unsupported(node, "Resize invalid scales"));
        }
        for (&axis, scale) in axes.iter().zip(raw) {
            scales[axis] = scale;
        }
    } else {
        let sizes = constant_i64(graph, node, 3)?;
        if sizes.len() != axes.len() {
            return Err(unsupported(node, "Resize invalid sizes"));
        }
        for (&axis, size) in axes.iter().zip(sizes) {
            if usize::try_from(size).ok() != Some(out_shape[axis]) {
                return Err(unsupported(node, "Resize sizes disagree with output"));
            }
            scales[axis] = size as f32 / in_shape[axis] as f32;
        }
    }
    if in_shape
        .iter()
        .zip(out_shape)
        .enumerate()
        .any(|(i, (a, b))| a != b && !axes.contains(&i))
    {
        return Err(unsupported(node, "Resize changed an unselected axis"));
    }
    Ok(scales)
}

/// Plan only a direct filter. Computed FP32 filters use the ordinary
/// padded layout unless an exclusive half-to-float Cast can be elided.
/// Materialize the public resize normally whenever this proof fails.
pub(super) fn resize_call(
    graph: &Graph,
    resize: &Node,
    info: &ffi::NxrtDriftDeviceInfo,
) -> Option<(NodeId, Node)> {
    if resize.op_type != "Resize"
        || info.capabilities & u64::from(ffi::NXRT_DRIFT_FFI_TENSOR_OPS) == 0
    {
        return None;
    }
    let [Some(output)] = resize.outputs() else {
        return None;
    };
    let anchor = doubled_conv(graph, resize, *output)?;
    let conv = graph.node(anchor);
    let packed = graph.value(*output).dtype() != DataType::Float32;
    if !crate::region::spatial::doubled_storage(
        packed,
        crate::drift::builder::supports_x(info, 256),
        info.max_workgroup_bytes,
    ) {
        return None;
    }
    let filter = conv.inputs()[1]?;
    if !packed
        && half_conv_weight_source(graph, filter).is_none()
        && !(graph.inputs().contains(&filter) && dense_filter_port(graph, filter).is_some())
    {
        return None;
    }
    let call = fixed::spatial::Spatial::conv(graph, conv, None, resize.inputs()[0]);
    fixed::select(graph, &call)?;
    Some((anchor, call))
}

// Recognize sampling independently of device and filter layout eligibility.
pub(super) fn doubled_conv(graph: &Graph, node: &Node, output: ValueId) -> Option<NodeId> {
    if !is_graph_resize(graph, node)
        || graph.outputs().contains(&output)
        || node
            .attr("mode")
            .and_then(|a| a.as_str())
            .unwrap_or("nearest")
            != "nearest"
        || node.attr("coordinate_transformation_mode")?.as_str()? != "asymmetric"
        || node.attr("nearest_mode")?.as_str()? != "floor"
    {
        return None;
    }
    let [(consumer, 0)] = graph.uses(output)[..] else {
        return None;
    };
    let conv = graph.node(consumer);
    if conv.op_type != "Conv"
        || !(is_graph_conv_or_transpose(graph, conv) || packed_convolution(graph, conv))
        || conv.has_runtime_artifact()
        || !conv.overload.is_empty()
        || conv.attr("group").and_then(|a| a.as_int()).unwrap_or(1) != 1
    {
        return None;
    }
    let src = logical_shape(graph, node.inputs()[0]?).ok()?;
    let dst = logical_shape(graph, output).ok()?;
    let [b, c, h, w] = src[..] else { return None };
    // Match the exact floor(float(index) / 2) mapping of the unfused shader.
    if src.contains(&0)
        || h.max(w) > 1 << 23
        || dst != [b, c, h * 2, w * 2]
        || w % 4 != 0
        || resize_scales(graph, node, &src, &dst).ok()? != [1., 1., 2., 2.]
    {
        return None;
    }
    Some(consumer)
}

pub(super) fn emit_graph_resize(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    x: &Value,
    output: ValueId,
) -> Result<Value> {
    let x_id = node.inputs()[0].unwrap();
    let in_shape = logical_shape(graph, x_id)?;
    let out_shape = logical_shape(graph, output)?;
    if in_shape.len() != out_shape.len() || in_shape.contains(&0) || out_shape.contains(&0) {
        return Err(unsupported(node, "Resize rank mismatch or empty shape"));
    }
    let scales = resize_scales(graph, node, &in_shape, &out_shape)?;
    let kept = retained_axes(&out_shape);
    if kept.len() > 4 {
        return Err(unsupported(node, "Resize exceeds four non-unit axes"));
    }
    let in_wire = aligned_wire(&in_shape, &out_shape)
        .ok_or_else(|| unsupported(node, "Resize input exceeds BHWC limits"))?;
    let out_wire = wire_shape(&out_shape)
        .ok_or_else(|| unsupported(node, "Resize output exceeds BHWC limits"))?;
    let mut wire_scales = [1.0f32; 4];
    for (slot, &axis) in kept.iter().enumerate() {
        wire_scales[4 - kept.len() + slot] = scales[axis];
    }
    let coord_mode = node
        .attr("coordinate_transformation_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("half_pixel");
    let nearest_mode = node
        .attr("nearest_mode")
        .and_then(|a| a.as_str())
        .unwrap_or("round_prefer_floor");
    let linear = node.attr("mode").and_then(|a| a.as_str()) == Some("linear");
    if linear && (in_wire[..2] != out_wire[..2] || wire_scales[..2] != [1., 1.]) {
        return Err(unsupported(
            node,
            "linear Resize requires unchanged leading dimensions",
        ));
    }
    let map_expr = |out_var: &str, in_dim: i32, out_dim: i32, scale: f32| -> String {
        if in_dim == out_dim && scale == 1.0 {
            return out_var.to_string();
        }
        let raw = match coord_mode {
            "asymmetric" => format!("(float({out_var}) / {scale:.9e}f)"),
            "half_pixel" => format!("((float({out_var}) + 0.5f) / {scale:.9e}f - 0.5f)"),
            "pytorch_half_pixel" => {
                if out_dim > 1 {
                    format!("((float({out_var}) + 0.5f) / {scale:.9e}f - 0.5f)")
                } else {
                    "0.0f".to_string()
                }
            }
            "align_corners" => {
                if out_dim > 1 {
                    format!(
                        "(float({out_var}) * float({in_m1}) / float({out_m1}))",
                        in_m1 = in_dim - 1,
                        out_m1 = out_dim - 1
                    )
                } else {
                    "0.0f".to_string()
                }
            }
            _ => unreachable!("validated coord_mode"),
        };
        if linear {
            return raw;
        }
        let rounded = match nearest_mode {
            "floor" => format!("int(floor({raw}))"),
            "ceil" => format!("int(ceil({raw}))"),
            "round_prefer_floor" => format!("int(ceil({raw} - 0.5f))"),
            _ => unreachable!("validated nearest_mode"),
        };
        format!("clamp({rounded}, 0, {})", in_dim - 1)
    };
    let [ib, ih, iw, ic] = in_wire;
    let [ob, oh, ow, oc] = out_wire;
    let mb = map_expr("ob", ib, ob, wire_scales[0]);
    let my = map_expr("oy", ih, oh, wire_scales[1]);
    let mx = map_expr("ox", iw, ow, wire_scales[2]);
    let mc = map_expr("oc", ic, oc, wire_scales[3]);
    if graph.value(x_id).dtype() != DataType::Float32 {
        let count = |shape: &[usize]| {
            nxrt_ir::checked_numel(shape)
                .filter(|&v| v <= i32::MAX as usize)
                .ok_or_else(|| unsupported(node, "Resize exceeds packed index limits"))
        };
        count(&in_shape)?;
        let total = count(&out_shape)?;
        if x.shape() != tensor(graph, x_id)?.shape() {
            return Err(unsupported(node, "Resize requires packed input"));
        }
        let target = tensor(graph, output)?;
        let grid = crate::region::builder::word_grid(target.shape()[3] as usize);
        let lane_body = if linear {
            linear_resize_lane(graph.value(x_id).dtype(), &mx, &mc, in_wire)
        } else {
            format!(
                r#"    int src = ((({mb}) * {ih} + ({my})) * {iw} + ({mx})) * {ic} + ({mc});
    int word = args.src.Read(0, 0, src / 8)[(src / 2) % 4];
    uint bits = (as_type<uint>(word) >> ((src & 1) * 16)) & 65535u;
    result[lane / 2] |= as_type<int>(bits << ((lane & 1) * 16));"#
            )
        };
        let body = format!(
            r#"
  int4 result = int4(0);
  for (int lane = 0; lane < 8; ++lane) {{
    int index = slice * 8 + lane;
    if (index >= {total}) break;
    int oc = index % {oc};
    int ox = (index / {oc}) % {ow};
    int oy = (index / {oc} / {ow}) % {oh};
    int ob = index / {oc} / {ow} / {oh};
    {lane_body}
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
        );
        let source = crate::packed_codecs::flat_program(grid, &[&body]);
        // SAFETY: The mapped coordinates are clamped to each input axis,
        // both linear offsets fit i32 and the last partial slice is masked.
        let result = unsafe {
            builder.shader(
                &source,
                &[(c"src", x)],
                &[(c"output", target)],
                Some(grid.map(|n| n as u32)),
                None,
            )
        }?;
        return Ok(result[0].clone());
    }
    let x_aligned = if x.shape() == in_wire {
        x.clone()
    } else {
        builder.reshape(x, in_wire)?
    };
    let slices = (oc as usize).div_ceil(4) as u32;
    let lane_body = if linear {
        linear_resize_lane(DataType::Float32, &mx, &mc, in_wire)
    } else {
        format!(
            r#"  int ib = {mb};
  int iy = {my};
  int ix = {mx};
    int ic_i = {mc};
    res[lane] = args.src.Read(ix, iy, ic_i / 4, ib)[ic_i % 4];"#
        )
    };
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int os = ucl::GetGlobalId<0>();
  int ox = ucl::GetGlobalId<1>();
  int ob_oy = ucl::GetGlobalId<2>();
  int ob = ob_oy / {oh};
  int oy = ob_oy % {oh};
  if (os >= args.output.Slices() || ox >= {ow} || ob >= {ob}) return;
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int oc = os * 4 + lane;
    if (oc >= {oc}) break;
    {lane_body}
  }}
  args.output.Write(res, ox, oy, os, ob);
}}
"#
    );
    // SAFETY: coordinates are clamped to `[0, in_dim - 1]` and output writes are bounds-checked.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", &x_aligned)],
            &[(c"output", Tensor::new(out_wire, Scalar::F32)?)],
            Some([slices, ow as u32, (ob * oh) as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

pub(super) fn emit_graph_split(
    graph: &Graph,
    builder: &mut Builder,
    values: &mut HashMap<ValueId, Value>,
    node: &Node,
    opset: u64,
) -> Result<()> {
    if opset < 11 {
        return Err(unsupported(node, "Split requires opset >= 11"));
    }
    let Some(Some(input_id)) = node.inputs().first() else {
        return Err(unsupported(node, "Split missing data input"));
    };
    let dtype = graph.value(*input_id).dtype();
    if !matches!(dtype, DataType::Float32 | DataType::Int64 | DataType::Bool) {
        return Err(unsupported(node, "Split requires FP32, INT64, or BOOL"));
    }
    let shape = logical_shape(graph, *input_id)?;
    let rank = shape.len();
    let raw_axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(0);
    let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank)
        .map_err(|error| unsupported(node, error))?[0];
    let num_outputs = node.outputs().len();
    if let Some(attr_n) = node.attr("num_outputs").and_then(|a| a.as_int())
        && attr_n as usize != num_outputs
    {
        return Err(unsupported(
            node,
            "Split num_outputs disagrees with output count",
        ));
    }
    let extent = shape[axis];
    let sizes: Vec<usize> = if node.inputs().get(1).copied().flatten().is_some() {
        constant_i64(graph, node, 1)?
            .into_iter()
            .map(|v| usize::try_from(v).map_err(|_| unsupported(node, "negative Split size")))
            .collect::<Result<Vec<_>>>()?
    } else if let Some(attr_split) = node.attr("split").and_then(|a| a.as_ints()) {
        attr_split
            .iter()
            .map(|&v| usize::try_from(v).map_err(|_| unsupported(node, "negative Split size")))
            .collect::<Result<Vec<_>>>()?
    } else {
        let chunk = extent.div_ceil(num_outputs);
        let mut remaining = extent;
        (0..num_outputs)
            .map(|_| {
                let take = remaining.min(chunk);
                remaining -= take;
                take
            })
            .collect()
    };
    if sizes.len() != num_outputs || sizes.iter().sum::<usize>() != extent {
        return Err(unsupported(node, "Split sizes do not partition axis"));
    }
    let kept = if dtype == DataType::Float32 {
        retained_axes(&shape)
    } else {
        (0..rank).collect()
    };
    if kept.len() > 4 {
        return Err(unsupported(node, "Split exceeds four non-unit axes"));
    }
    let input = bind_value(graph, builder, values, *input_id)?;
    let mut offset = 0usize;
    for (slot, &size) in sizes.iter().enumerate() {
        let Some(out_id) = node.outputs()[slot] else {
            offset += size;
            continue;
        };
        if graph.value(out_id).dtype() != dtype {
            return Err(unsupported(node, "Split output dtype mismatch"));
        }
        let mut expected = shape.clone();
        expected[axis] = size;
        if expected != logical_shape(graph, out_id)? || size == 0 {
            return Err(unsupported(node, "Split output shape mismatch or empty"));
        }
        let target = tensor(graph, out_id)?.shape();
        let sliced = if size == extent {
            input.clone()
        } else {
            let wire_pos = kept
                .iter()
                .position(|&a| a == axis)
                .ok_or_else(|| unsupported(node, "Split axis not retained in wire shape"))?;
            let wire_axis = 4 - kept.len() + wire_pos;
            let words = if dtype == DataType::Int64 && wire_axis == 3 {
                2
            } else {
                1
            };
            let mut start = [0; 4];
            let mut end = input.shape();
            start[wire_axis] = i32::try_from(offset * words)
                .map_err(|_| unsupported(node, "Split start overflow"))?;
            end[wire_axis] = i32::try_from((offset + size) * words)
                .map_err(|_| unsupported(node, "Split end overflow"))?;
            builder.slice(&input, start, end, [1; 4])?
        };
        let result = if sliced.shape() == target {
            sliced
        } else {
            builder.reshape(&sliced, target)?
        };
        values.insert(out_id, result);
        offset += size;
    }
    Ok(())
}

pub(super) fn emit_graph_reduce_l2(
    builder: &mut Builder,
    input: &Value,
    mask: u32,
) -> Result<Value> {
    let [b, h, w, c] = input.shape();
    let slices = (c as usize).div_ceil(4) as u32;
    // Fast single-pass coalesced ReduceL2 shader when reducing a single non-C axis
    // (`b`, `h`, or `w`), keeping `s = C/4` 100% coalesced with zero squared scratch tensor.
    if mask.count_ones() == 1 && (mask & 8) == 0 {
        let (out_shape, grid, shader) = match mask {
            1 => (
                [1, h, w, c],
                [slices, w as u32, h as u32],
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int x = ucl::GetGlobalId<1>();
  int y = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || x >= {w} || y >= {h}) return;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int bi = 0; bi < {b}; ++bi) {{
    float4 v = args.src.Read(x, y, s, bi);
    acc += v * v;
  }}
  float4 res = sqrt(acc);
  args.output.Write(res, x, y, s, 0);
}}
"#
                ),
            ),
            2 => (
                [b, 1, w, c],
                [slices, w as u32, b as u32],
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int x = ucl::GetGlobalId<1>();
  int bi = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || x >= {w} || bi >= {b}) return;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int yi = 0; yi < {h}; ++yi) {{
    float4 v = args.src.Read(x, yi, s, bi);
    acc += v * v;
  }}
  float4 res = sqrt(acc);
  args.output.Write(res, x, 0, s, bi);
}}
"#
                ),
            ),
            4 => (
                [b, h, 1, c],
                [slices, h as u32, b as u32],
                format!(
                    r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int yi = ucl::GetGlobalId<1>();
  int bi = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || yi >= {h} || bi >= {b}) return;
  float4 acc = ucl::Init<float4>(0.0f);
  for (int xi = 0; xi < {w}; ++xi) {{
    float4 v = args.src.Read(xi, yi, s, bi);
    acc += v * v;
  }}
  float4 res = sqrt(acc);
  args.output.Write(res, 0, yi, s, bi);
}}
"#
                ),
            ),
            _ => unreachable!("validated mask"),
        };
        // SAFETY: grid coordinates and loop bounds match exact `[b, h, w, c]` extents.
        let res = unsafe {
            builder.shader(
                &shader,
                &[(c"src", input)],
                &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
                Some(grid),
                None,
            )
        }?;
        return Ok(res[0].clone());
    }
    let sq = builder.binary(Binary::Mul, input, input)?;
    let sum = builder.reduce(crate::drift::builder::Reduction::Sum, &sq, mask)?;
    builder.unary(Unary::Sqrt, &sum)
}

pub(super) fn row_major_strides(dims: &[usize]) -> Result<Vec<i32>> {
    let mut strides = vec![1i32; dims.len()];
    let mut acc = 1usize;
    for i in (0..dims.len()).rev() {
        strides[i] =
            i32::try_from(acc).map_err(|_| invalid("high-rank tensor stride exceeds i32 range"))?;
        acc = acc
            .checked_mul(dims[i])
            .ok_or_else(|| invalid("high-rank tensor element count overflows"))?;
    }
    if acc > i32::MAX as usize {
        return Err(invalid("high-rank tensor element count exceeds i32 range"));
    }
    Ok(strides)
}

pub(super) fn emit_nd_tile(
    builder: &mut Builder,
    node: &Node,
    input: &Value,
    in_dims: &[usize],
    out_dims: &[usize],
    out_wire: [i32; 4],
) -> Result<Value> {
    let in_strides = row_major_strides(in_dims).map_err(|e| unsupported(node, e))?;
    let out_strides = row_major_strides(out_dims).map_err(|e| unsupported(node, e))?;
    let [_ib, ih, iw, ic] = input.shape();
    let [ob, oh, ow, oc] = out_wire;
    let mut coord_map = String::new();
    for d in 0..out_dims.len() {
        let os = out_strides[d];
        let id = in_dims[d] as i32;
        let is = in_strides[d];
        coord_map.push_str(&format!(
            "    {{ int coord = rem / {os}; rem -= coord * {os}; in_flat += (coord % {id}) * {is}; }}\n"
        ));
    }
    let slices = (oc as usize).div_ceil(4) as u32;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int os = ucl::GetGlobalId<0>();
  int ox = ucl::GetGlobalId<1>();
  int ob_oy = ucl::GetGlobalId<2>();
  int ob = ob_oy / {oh};
  int oy = ob_oy % {oh};
  if (os >= args.output.Slices() || ox >= {ow} || ob >= {ob}) return;
  float4 res = ucl::Init<float4>(0.0f);
  int base_flat = ((ob * {oh} + oy) * {ow} + ox) * {oc} + os * 4;
  for (int lane = 0; lane < 4; ++lane) {{
    int c_lane = os * 4 + lane;
    if (c_lane >= {oc}) break;
    int rem = base_flat + lane;
    int in_flat = 0;
{coord_map}    int ic_i = in_flat % {ic};
    int t = in_flat / {ic};
    int ix_i = t % {iw};
    t /= {iw};
    int iy_i = t % {ih};
    int ib_i = t / {ih};
    res[lane] = args.src.Read(ix_i, iy_i, ic_i / 4, ib_i)[ic_i % 4];
  }}
  args.output.Write(res, ox, oy, os, ob);
}}
"#
    );
    // SAFETY: `in_flat` is bounded by input numel and output indices are bounds-checked.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", input)],
            &[(c"output", Tensor::new(out_wire, Scalar::F32)?)],
            Some([slices, ow as u32, (ob * oh) as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

pub(super) fn emit_nd_transpose(
    builder: &mut Builder,
    node: &Node,
    input: &Value,
    in_dims: &[usize],
    out_dims: &[usize],
    perm: &[i64],
    (out_wire, scalar): ([i32; 4], Scalar),
) -> Result<Value> {
    let vector = match scalar {
        Scalar::F32 => "float4",
        Scalar::I32 => "int4",
        _ => return Err(unsupported(node, "unsupported transpose storage")),
    };
    if !nxrt_ir::checked_numel(in_dims).is_some_and(|n| n > 0 && n <= i32::MAX as usize) {
        return Err(unsupported(node, "transpose exceeds signed word offsets"));
    }
    let in_strides = row_major_strides(in_dims).map_err(|e| unsupported(node, e))?;
    let out_strides = row_major_strides(out_dims).map_err(|e| unsupported(node, e))?;
    let [_ib, ih, iw, ic] = input.shape();
    let [ob, oh, ow, oc] = out_wire;
    let mut coord_map = String::new();
    for (d, &src_axis) in perm.iter().enumerate() {
        let os = out_strides[d];
        let is = in_strides[src_axis as usize];
        coord_map.push_str(&format!(
            "    {{ int coord = rem / {os}; rem -= coord * {os}; in_flat += coord * {is}; }}\n"
        ));
    }
    let slices = (oc as usize).div_ceil(4) as u32;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int os = ucl::GetGlobalId<0>();
  int ox = ucl::GetGlobalId<1>();
  int ob_oy = ucl::GetGlobalId<2>();
  int ob = ob_oy / {oh};
  int oy = ob_oy % {oh};
  if (os >= args.output.Slices() || ox >= {ow} || ob >= {ob}) return;
  {vector} res = ucl::Init<{vector}>(0);
  int base_flat = ((ob * {oh} + oy) * {ow} + ox) * {oc} + os * 4;
  for (int lane = 0; lane < 4; ++lane) {{
    int c_lane = os * 4 + lane;
    if (c_lane >= {oc}) break;
    int rem = base_flat + lane;
    int in_flat = 0;
{coord_map}    int ic_i = in_flat % {ic};
    int t = in_flat / {ic};
    int ix_i = t % {iw};
    t /= {iw};
    int iy_i = t % {ih};
    int ib_i = t / {ih};
    res[lane] = args.src.Read(ix_i, iy_i, ic_i / 4, ib_i)[ic_i % 4];
  }}
  args.output.Write(res, ox, oy, os, ob);
}}
"#
    );
    // SAFETY: `perm` is a validated bijection so `in_flat` is strictly within input bounds.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", input)],
            &[(c"output", Tensor::new(out_wire, scalar)?)],
            Some([slices, ow as u32, (ob * oh) as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

fn emit_graph_conv1d_bias(
    builder: &mut Builder,
    y: &Value,
    bias: &Value,
    batch: usize,
    oc: usize,
    ow: usize,
) -> Result<Value> {
    let b_flat = builder.reshape(bias, [1, 1, 1, oc as i32])?;
    let out_shape = [1, batch as i32, oc as i32, ow as i32];
    let slices = ow.div_ceil(4) as u32;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int c = ucl::GetGlobalId<1>();
  int b = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || c >= {oc} || b >= {batch}) return;
  float4 v = args.src.Read(c, b, s, 0);
  float bv = args.bias.Read(0, 0, c / 4, 0)[c % 4];
  float4 biased = v + ucl::Init<float4>(bv);
  args.output.Write(biased, c, b, s, 0);
}}
"#
    );
    // SAFETY: coordinates are bounds-checked against exact `[1, batch, oc, ow]` and `[1, 1, 1, oc]` extents.
    let res = unsafe {
        builder.shader(
            &shader,
            &[(c"src", y), (c"bias", &b_flat)],
            &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
            Some([slices, oc as u32, batch as u32]),
            None,
        )
    }?;
    Ok(res[0].clone())
}

const TEMPORAL_PATCH_ELEMENTS: usize = 16_000_000;
pub(super) const MAX_IM2COL_WIDTH: usize = TEMPORAL_PATCH_ELEMENTS / 64;

// Bound each intermediate to the same budget as the full projection. Avoid
// expanding a single direct dispatch into an unbounded number of graph nodes.
fn temporal_patch_limit(ic: usize, oc: usize, taps: usize, width: usize) -> Option<i32> {
    let limit = TEMPORAL_PATCH_ELEMENTS
        .checked_div(width)?
        .checked_div(taps)?;
    (ic >= 64 && limit > 0 && oc.div_ceil(limit) <= 64).then_some(limit as i32)
}
pub(super) fn transpose_columns_fit(columns: usize, width: usize) -> bool {
    columns
        .checked_mul(width)
        .is_some_and(|n| n <= TEMPORAL_PATCH_ELEMENTS)
}
fn emit_graph_conv1d_or_transpose(
    graph: &Graph,
    builder: &mut Builder,
    node: &Node,
    inputs: &[Value],
    output: ValueId,
    subgroup: bool,
) -> Result<Value> {
    let transposed = node.op_type == "ConvTranspose";
    let (x, w, bias) = match inputs {
        [x, w] => (x, w, None),
        [x, w, b] => (x, w, Some(b)),
        _ => return Err(unsupported(node, "Conv1d expects 2 or 3 inputs")),
    };
    let x_shape = logical_shape(graph, node.inputs()[0].unwrap())?;
    let w_shape = logical_shape(graph, node.inputs()[1].unwrap())?;
    let y_shape = logical_shape(graph, output)?;
    let ([batch, ic, iw], [w0, w1, kw], [out_b, oc, ow]) =
        (x_shape.as_slice(), w_shape.as_slice(), y_shape.as_slice())
    else {
        return Err(unsupported(node, "Conv1d expects rank-3 tensors"));
    };
    let (&batch, &ic, &iw, &w0, &w1, &kw, &out_b, &oc, &ow) =
        (batch, ic, iw, w0, w1, kw, out_b, oc, ow);
    if batch == 0 || out_b != batch || ic == 0 || oc == 0 || kw == 0 || iw == 0 || ow == 0 {
        return Err(unsupported(node, "Conv1d expects nonempty dimensions"));
    }
    let groups = usize::try_from(node.attr("group").and_then(|a| a.as_int()).unwrap_or(1))
        .ok()
        .filter(|&g| g > 0 && ic.is_multiple_of(g) && oc.is_multiple_of(g))
        .ok_or_else(|| unsupported(node, "Conv1d groups must divide both channel counts"))?;
    let inputs_per_group = ic / groups;

    if transposed {
        if groups != 1 || w0 != ic || w1 != oc {
            return Err(unsupported(node, "ConvTranspose1d weight shape mismatch"));
        }
    } else if w0 != oc || w1 != inputs_per_group {
        return Err(unsupported(node, "Conv1d weight shape mismatch"));
    }
    let sw = node
        .attr("strides")
        .and_then(|a| a.as_ints())
        .and_then(|s| s.first().copied())
        .unwrap_or(1) as i32;
    let dw = node
        .attr("dilations")
        .and_then(|a| a.as_ints())
        .and_then(|d| d.first().copied())
        .unwrap_or(1) as i32;
    let pl = node
        .attr("pads")
        .and_then(|a| a.as_ints())
        .and_then(|p| p.first().copied())
        .unwrap_or(0) as i32;
    let pr = node
        .attr("pads")
        .and_then(|a| a.as_ints())
        .and_then(|p| p.get(1).copied())
        .unwrap_or(pl as i64) as i32;
    if sw <= 0 || dw <= 0 || pl < 0 || pr < 0 {
        return Err(unsupported(node, "Conv1d invalid stride/dilation/pad"));
    }

    let x_4d = builder.reshape(x, [1, batch as i32, ic as i32, iw as i32])?;
    let out_shape = [1, batch as i32, oc as i32, ow as i32];
    let slices = ow.div_ceil(4) as u32;

    if transposed {
        if batch == 1
            && dw == 1
            && let Some(oc_kw) = oc.checked_mul(kw)
            && transpose_columns_fit(oc_kw, iw)
        {
            // Fast GEMM + col2im path (covers all Oobleck/HiFi-GAN upsample layers).
            let w_flat = builder.reshape(w, [1, 1, ic as i32, oc_kw as i32])?;
            let w_t = builder.transpose(&w_flat, [0, 1, 3, 2])?;
            let col = builder.matmul(&w_t, &x_4d)?;
            let bias_expr = if bias.is_some() {
                "args.bias.Read(0, 0, c / 4, 0)[c % 4]"
            } else {
                "0.0f"
            };
            let shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int c = ucl::GetGlobalId<1>();
  if (s >= args.output.Slices() || c >= {oc}) return;
  float b_val = {bias_expr};
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int ox = s * 4 + lane;
    if (ox >= {ow}) continue;
    int x_pad = ox + {pl};
    int kx0 = (x_pad >= 0) ? (x_pad % {sw}) : (({sw} - ((-x_pad) % {sw})) % {sw});
    int ix = (x_pad - kx0) / {sw};
    float sum = b_val;
    int row_base = c * {kw};
    for (int kx = kx0; kx < {kw}; kx += {sw}) {{
      if (ix < 0) break;
      if (ix < {iw}) {{
        sum += args.col.Read(row_base + kx, 0, ix / 4, 0)[ix % 4];
      }}
      ix -= 1;
    }}
    res[lane] = sum;
  }}
  args.output.Write(res, c, 0, s, 0);
}}
"#
            );
            let b_flat = bias
                .map(|b| builder.reshape(b, [1, 1, 1, oc as i32]))
                .transpose()?;
            let mut sh_ins: Vec<(&std::ffi::CStr, &Value)> = vec![(c"col", &col)];
            if let Some(bf) = b_flat.as_ref() {
                sh_ins.push((c"bias", bf));
            }
            // SAFETY: all coordinates are checked against `[1, 1, oc*kw, iw]` and `[1, 1, oc, ow]`.
            let res = unsafe {
                builder.shader(
                    &shader,
                    &sh_ins,
                    &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
                    Some([slices, oc as u32, 1]),
                    None,
                )
            }?;
            return Ok(res[0].clone());
        }
        if batch == 1
            && dw == 1
            && subgroup
            && let Some(result) =
                overlap::project(builder, &x_4d, w, bias, [ic, iw, oc, ow, kw], [sw, pl, pr])?
        {
            return Ok(result);
        }
        // For long signals reuse the batched patch path. Each tile owns
        // whole output channels, so overlap only needs a local reduction.
        if batch == 1
            && dw == 1
            && let Some(limit) = temporal_patch_limit(ic, oc, kw, iw)
        {
            return emit_transpose_patches(graph, builder, node, inputs, output, false, limit);
        }
        // General direct 1D ConvTranspose fallback.
        let w_4d = builder.reshape(w, [1, ic as i32, oc as i32, kw as i32])?;
        let bias_expr = if bias.is_some() {
            "args.bias.Read(0, 0, c / 4, 0)[c % 4]"
        } else {
            "0.0f"
        };
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int c = ucl::GetGlobalId<1>();
  int b = ucl::GetGlobalId<2>();
  if (s >= args.output.Slices() || c >= {oc} || b >= {batch}) return;
  float b_val = {bias_expr};
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int ox = s * 4 + lane;
    if (ox >= {ow}) continue;
    int x_pad = ox + {pl};
    int kx0 = (x_pad >= 0) ? (x_pad % {sw}) : (({sw} - ((-x_pad) % {sw})) % {sw});
    int ix0 = (x_pad - kx0) / {sw};
    float sum = b_val;
    for (int ic_i = 0; ic_i < {ic}; ++ic_i) {{
      int ix = ix0;
      for (int kx = kx0; kx < {kw}; kx += {sw}) {{
        if (ix < 0) break;
        if (ix < {iw}) {{
          float xv = args.src.Read(ic_i, b, ix / 4, 0)[ix % 4];
          float wv = args.weights.Read(c, ic_i, kx / 4, 0)[kx % 4];
          sum += xv * wv;
        }}
        ix -= 1;
      }}
    }}
    res[lane] = sum;
  }}
  args.output.Write(res, c, b, s, 0);
}}
"#
        );
        let b_flat = bias
            .map(|b| builder.reshape(b, [1, 1, 1, oc as i32]))
            .transpose()?;
        let mut sh_ins: Vec<(&std::ffi::CStr, &Value)> = vec![(c"src", &x_4d), (c"weights", &w_4d)];
        if let Some(bf) = b_flat.as_ref() {
            sh_ins.push((c"bias", bf));
        }
        // SAFETY: coordinates are checked against `[1, batch, ic, iw]`, `[1, ic, oc, kw]`, `[1, batch, oc, ow]`.
        let res = unsafe {
            builder.shader(
                &shader,
                &sh_ins,
                &[(c"output", Tensor::new(out_shape, Scalar::F32)?)],
                Some([slices, oc as u32, batch as u32]),
                None,
            )
        }?;
        return Ok(res[0].clone());
    }

    // Non-transposed 1D Conv:
    // Case 1: Pointwise kw==1, sw==1, pads==0 -> direct GPU GEMM.
    if groups == 1 && batch == 1 && kw == 1 && sw == 1 && pl == 0 && pr == 0 && iw == ow {
        let w_mat = builder.reshape(w, [1, 1, oc as i32, ic as i32])?;
        let y = builder.matmul(&w_mat, &x_4d)?;
        return match bias {
            Some(b) => emit_graph_conv1d_bias(builder, &y, b, batch, oc, ow),
            None => Ok(y),
        };
    }

    // Case 2: im2col + GPU GEMM (fast tiled Metal matmul). Only materialize zero-padded
    // im2col entries when there are no padded taps OR weights are constant finite initializers
    // (preserving IEEE-754 `0 * Inf` semantics for runtime weights with padded borders).
    let last_tap = (ow as i64 - 1)
        .checked_mul(sw as i64)
        .and_then(|a| a.checked_add((kw as i64 - 1).checked_mul(dw as i64)?));
    let no_pad_taps = pl == 0 && last_tap.is_some_and(|t| t < iw as i64);
    let weights_finite_const = node
        .inputs()
        .get(1)
        .copied()
        .flatten()
        .filter(|&id| graph.is_constant_initializer(id))
        .and_then(|id| graph.initializers().get(&id))
        .is_some_and(|wref| match wref {
            WeightRef::Inline(td) if td.dtype == DataType::Float32 => td
                .data
                .chunks_exact(4)
                .all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()),
            _ => false,
        });
    if groups == 1
        && batch == 1
        && (no_pad_taps || weights_finite_const)
        && let Some(ic_kw) = ic.checked_mul(kw)
        && ic_kw > 0
        && ic_kw <= MAX_IM2COL_WIDTH
    {
        let w_mat = builder.reshape(w, [1, 1, oc as i32, ic_kw as i32])?;
        let emit_im2col_chunk = |builder: &mut Builder,
                                 x_4d: &Value,
                                 start_ox: usize,
                                 chunk_w: usize|
         -> Result<Value> {
            let col_shape = [1, 1, ic_kw as i32, chunk_w as i32];
            let chunk_slices = chunk_w.div_ceil(4) as u32;
            let im2col_shader = format!(
                r#"
MAIN_FUNCTION($0) {{
  int s = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  if (s >= args.output.Slices() || row >= {ic_kw}) return;
  int ic_i = row / {kw};
  int fx = row % {kw};
  int tap_off = fx * {dw} - {pl};
  float4 res = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int local_ox = s * 4 + lane;
    if (local_ox >= {chunk_w}) continue;
    int ox = {start_ox} + local_ox;
    int ix = ox * {sw} + tap_off;
    if (ix >= 0 && ix < {iw}) {{
      res[lane] = args.src.Read(ic_i, 0, ix / 4, 0)[ix % 4];
    }}
  }}
  args.output.Write(res, row, 0, s, 0);
}}
"#
            );
            // SAFETY: `row < ic*kw` and `0 <= ix < iw` are explicitly guarded.
            let col = unsafe {
                builder.shader(
                    &im2col_shader,
                    &[(c"src", x_4d)],
                    &[(c"output", Tensor::new(col_shape, Scalar::F32)?)],
                    Some([chunk_slices, ic_kw as u32, 1]),
                    None,
                )
            }?;
            builder.matmul(&w_mat, &col[0])
        };

        let y = if ic_kw
            .checked_mul(ow)
            .is_some_and(|n| n <= TEMPORAL_PATCH_ELEMENTS)
        {
            emit_im2col_chunk(builder, &x_4d, 0, ow)?
        } else {
            let max_chunk_w = ((TEMPORAL_PATCH_ELEMENTS / ic_kw) & !3).max(64);
            let mut chunks = Vec::new();
            let mut pos = 0usize;
            while pos < ow {
                let cw = (ow - pos).min(max_chunk_w);
                chunks.push(emit_im2col_chunk(builder, &x_4d, pos, cw)?);
                pos += cw;
            }
            builder.concat(&chunks, 3)?
        };
        return match bias {
            Some(b) => emit_graph_conv1d_bias(builder, &y, b, batch, oc, ow),
            None => Ok(y),
        };
    }

    // Treat NCW as NCHW with a singleton height. The spatial program
    // tiles dense filters and skips out-of-range taps even for nonfinite
    // runtime weights. Grouped and dilated filters use its scalar fallback.
    let x = builder.reshape(x, [batch as i32, ic as i32, 1, iw as i32])?;
    let w = builder.reshape(w, [oc as i32, inputs_per_group as i32, 1, kw as i32])?;
    let bias = bias
        .map(|b| builder.reshape(b, [1, oc as i32, 1, 1]))
        .transpose()?;
    let y = crate::region::spatial::emit_graph_conv3d(
        builder,
        subgroup,
        &x,
        &w,
        bias.as_ref(),
        [1, 1, iw as i32],
        [1, 1, kw as i32],
        [1, 1, ow as i32],
        [1, 1, sw],
        [1, 1, dw],
        [0, 0, pl],
        groups as i32,
        false,
    )?;
    builder.reshape(&y, out_shape)
}
