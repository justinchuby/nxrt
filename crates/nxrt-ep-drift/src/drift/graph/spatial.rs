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

mod resize;
pub(super) use resize::*;

mod transforms;
pub(super) use transforms::*;

mod temporal;
pub(super) use temporal::*;
