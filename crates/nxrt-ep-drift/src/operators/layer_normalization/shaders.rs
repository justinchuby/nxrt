use super::*;

pub(super) fn format(storage: i32) -> Option<WordFormat> {
    match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    }
}

pub(super) fn round(builder: &mut Builder<'_>, value: Value, storage: i32) -> Result<Value> {
    let Some(format) = format(storage) else {
        return Ok(value);
    };
    let shape = value.shape();
    let count = shape.iter().product();
    let value = builder.reshape(value, [1, 1, 1, count])?;
    let packed = builder.cast_float16_words(value, count, format, false)?;
    let value = builder.cast_float16_words(packed, count, format, true)?;
    builder.reshape(value, shape)
}

pub(super) fn broadcast(
    builder: &mut Builder<'_>,
    op: Binary,
    left: Value,
    right: Value,
) -> Result<Value> {
    let right = builder.tile(right, left.shape())?;
    builder.elementwise(op, left, right, left.shape())
}

// Only lower a single dense result with FP32 statistics. Each parameter
// vector and row must occupy complete transport words.
pub(super) fn packed_affine(kind: &Kind, g: &Descriptor) -> Option<i32> {
    if g.stash != 0
        || !matches!(g.storage, 1 | 2)
        || g.scale_storage != g.storage
        || g.flags & !1 != 0
        || g.columns < 32
        || g.columns % 2 != 0
        || g.columns > i32::MAX - 256
        || (g.flags & 1 != 0 && g.bias != g.scale)
    {
        return None;
    }
    match kind {
        Kind::Layer if g.scale == [1, 1, 1, g.columns] && g.columns <= 8192 => Some(g.columns),
        Kind::Group {
            per_channel: true, ..
        } if g.input[2] % 2 == 0 && g.scale == [1, 1, g.input[2], 1] => Some(g.input[2]),
        _ => None,
    }
}

// A single workgroup reduces a contiguous row without widening whole
// activations. The affine steps retain ONNX's intermediate rounding.
pub(super) fn packed_layer(
    mut builder: Builder<'_>,
    g: &Descriptor,
    params: i32,
    group: bool,
    threads: u32,
) -> Result<crate::drift::HostExecutable> {
    let words = [1, 1, 1, g.rows * g.columns / 2];
    let params = [1, 1, 1, params / 2];
    let mut ports = vec![(c"source", builder.word_input(words)?)];
    if let Some(add) = g.swish.and_then(|v| v.add) {
        ports.push((
            c"residual",
            builder.word_input([1, 1, 1, add.elements(g) / 2])?,
        ));
    }
    ports.push((c"scale", builder.word_input(params)?));
    let bias = g.flags & 1 != 0;
    if bias {
        ports.push((c"bias", builder.word_input(params)?));
    }
    let ty = if g.storage == 1 { "half" } else { "bfloat" };
    let source = packed_source(
        ty,
        g.columns,
        f32::from_bits(g.epsilon_bits),
        bias,
        threads,
        group.then_some(g.input),
        g.swish,
    );
    let out = builder.named_word_shader_workgroup(
        &ports,
        words,
        [threads as i32, g.rows, 1],
        [threads, 1, 1],
        &source,
    )?;
    builder.finish(&[out])
}

pub(crate) fn packed_source(
    ty: &str,
    width: i32,
    epsilon: f32,
    bias: bool,
    threads: u32,
    group: Option<[i32; 4]>,
    swish: Option<Swish>,
) -> String {
    // A complete subgroup stripe assigns the same number of elements to
    // each lane. Keep a bounded private copy at source precision through
    // both reductions and the affine pass, preserving the FP32 sum order.
    // Cap at 128 half values per lane. Longer rows keep streaming, as
    // do tails that would need a different trip count for some lanes.
    let keep_row =
        group.is_none() && threads == 32 && (32..=4096).contains(&width) && width % 32 == 0;
    let unroll = if keep_row {
        "#pragma clang loop unroll(full)"
    } else if group.is_some() && width >= 32768 {
        // Expose independent loads in long group rows without changing
        // the reduction order or retaining the entire row.
        "#pragma clang loop unroll_count(8)"
    } else {
        ""
    };
    let reduce = if threads == 1 { "" } else { "simd_sum" };
    let bias = if bias {
        format!(
            "y = float({ty}(y)) + float(reinterpret_cast<device const {ty}*>(args.bias.GetHandle())[index]);"
        )
    } else {
        String::new()
    };
    // Preserve the Add output rounding before both reads of the activation.
    let load = match (swish.and_then(|v| v.add), group) {
        (Some(mode), Some(input)) => {
            let offset = match mode {
                Residual::Dense => "(start+col)".to_owned(),
                Residual::Channel => format!("((start+col)/{})", input[3]),
            };
            format!(
                "float({ty}(float(x[col])+float(reinterpret_cast<device const {ty}*>(args.residual.GetHandle())[{offset}])))"
            )
        }
        _ => "float(x[col])".to_owned(),
    };
    let iterations = if keep_row {
        format!("for (int i=0; i<{}; ++i)", width / 32)
    } else {
        format!("for (int col=lane; col<{width}; col+={threads})")
    };
    let column = if keep_row {
        "int col = lane + i*32;\n    "
    } else {
        ""
    };
    let (stats, index, normalized) = if let Some(input) = group {
        (
            format!(
                r#"
  float2 moments = float2(0.0f);
  {unroll}
  for (int col=lane; col<{width}; col+={threads}) {{
    float v = {load};
    moments += float2(v, v*v);
  }}
  threadgroup float2 sums[8];
  moments = simd_sum(moments);
  if ((lane & 31)==0) sums[lane >> 5] = moments;
  ucl::SyncThreads<WorkGroup, Local>();
  float2 partial = (lane & 31)<8 ? sums[lane & 31] : float2(0.0f);
  float2 averages = simd_sum(partial) / float({width});
  float mean = averages.x;
  float variance = averages.y - mean*mean;
  // When subtraction loses ten or more bits, FP32 moments leave
  // little headroom over half precision. All simdgroups reduce the
  // same eight partials, so the retry is uniform across the row.
  threadgroup float deviations[8];
  if (variance <= averages.y * 0x1p-10f) {{
    float ss = 0.0f;
    for (int col=lane; col<{width}; col+={threads}) {{
      float d = {load} - mean;
      ss += d*d;
    }}
    ss = simd_sum(ss);
    if ((lane & 31)==0) deviations[lane >> 5] = ss;
    ucl::SyncThreads<WorkGroup, Local>();
    float part = (lane & 31)<8 ? deviations[lane & 31] : 0.0f;
    variance = simd_sum(part) / float({width});
  }}
  float stddev = sqrt(variance + {epsilon:e}f);
"#
            ),
            format!("((start + col) / {}) % {}", input[3], input[2]),
            format!("({load}-mean)/stddev"),
        )
    } else {
        let (declaration, read, element) = if keep_row {
            (
                format!("{ty} cached[{}];", width / 32),
                "cached[i] = x[lane + i*32];",
                "float(cached[i])",
            )
        } else {
            (String::new(), "", "float(x[col])")
        };
        (
            format!(
                r#"  {declaration}
  float sum = 0.0f;
  {unroll}
  {iterations} {{
    {read}
    sum += {element};
  }}
  float mean = {reduce}(sum) / float({width});
  float ss = 0.0f;
  {unroll}
  {iterations} {{
    float v = {element}-mean;
    ss = fma(v,v,ss);
  }}
  float inv = 1.0f / sqrt({reduce}(ss) / float({width}) + {epsilon:e}f);
"#
            ),
            "col".to_string(),
            format!("({element}-mean)*inv"),
        )
    };
    let store = if let Some(Swish { alpha: bits, .. }) = swish {
        let gate = crate::elementary_contrib::swish_body(ty, bits, "");
        format!("float v = float({ty}(y));{gate}\n    out[col] = {ty}(v);")
    } else {
        format!("out[col] = {ty}(y);")
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  // Keep mean rounding separate from centering and the variance difference.
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  int lane = ucl::GetLocalId<0>();
  int start = ucl::GetGroupId<1>() * {width};
  device const {ty}* x = reinterpret_cast<device const {ty}*>(args.source.GetHandle()) + start;
  device const {ty}* gamma = reinterpret_cast<device const {ty}*>(args.scale.GetHandle());
  device {ty}* out = reinterpret_cast<device {ty}*>(args.output.GetHandle()) + start;
  {stats}
  {unroll}
  {iterations} {{
    {column}int index = {index};
    float y = float({ty}({normalized})) * float(gamma[index]);
    {bias}
    {store}
  }}
}}
"#
    )
}

pub(crate) fn row_affine(channels: i32, scale: [i32; 4], bias: Option<[i32; 4]>) -> bool {
    let shared = |v| v == [1; 4] || v == [1, 1, 1, channels];
    (128..=4096).contains(&channels)
        && channels % 4 == 0
        && shared(scale)
        && bias.is_none_or(shared)
}

pub(crate) fn row_source(
    height: i32,
    channels: i32,
    epsilon: f32,
    scale: [i32; 4],
    bias: Option<[i32; 4]>,
) -> String {
    let read = |name: &str, shape| {
        if shape == [1; 4] {
            format!("ucl::Init<float4>(args.{name}.Read(0, 0, 0).x)")
        } else {
            format!("args.{name}.Read(0, 0, slice)")
        }
    };
    let gain = read("gain", scale);
    let add = bias
        .map(|shape| format!("result += {};", read("bias", shape)))
        .unwrap_or_default();
    // Retain centered variance even for nearly constant rows. No activation
    // or row statistic crosses a dispatch boundary. Subtract the residual
    // mean separately so it survives when the offset dwarfs the variation.
    format!(
        r#"
MAIN_FUNCTION($0) {{
  #pragma clang fp reassociate(off)
  #pragma clang fp contract(off)
  int lane = ucl::GetLocalId<0>();
  int x = ucl::GetGlobalId<1>();
  int plane = ucl::GetGlobalId<2>();
  int y = plane % {height};
  int b = plane / {height};
  float4 sum = ucl::Init<float4>(0.0f);
  for (int slice = lane; slice < {slices}; slice += 32) {{
    sum += args.src.Read(x, y, slice, b);
  }}
  float mean = ucl::SubGroupReduceAdd(sum.x + sum.y + sum.z + sum.w) / float({channels});
  float4 residual = ucl::Init<float4>(0.0f);
  float4 ss = ucl::Init<float4>(0.0f);
  for (int slice = lane; slice < {slices}; slice += 32) {{
    float4 d = args.src.Read(x, y, slice, b) - ucl::Init<float4>(mean);
    residual += d;
    ss += d * d;
  }}
  float correction = ucl::SubGroupReduceAdd(residual.x + residual.y + residual.z + residual.w) / float({channels});
  float variance = ucl::SubGroupReduceAdd(ss.x + ss.y + ss.z + ss.w) / float({channels}) - correction * correction;
  if (variance < 0.0f) variance = 0.0f;
  float dev = sqrt(variance + ucl::Reinterpret<uint, float>({eps}u));
  for (int slice = lane; slice < {slices}; slice += 32) {{
    float4 d = args.src.Read(x, y, slice, b) - ucl::Init<float4>(mean);
    d -= ucl::Init<float4>(correction);
    float4 result = (d / ucl::Init<float4>(dev)) * {gain};
    {add}
    args.output.Write(result, x, y, slice, b);
  }}
}}
"#,
        slices = channels / 4,
        eps = epsilon.to_bits()
    )
}

pub(super) fn fp32_rows(kind: &Kind, g: &Descriptor) -> bool {
    matches!(kind, Kind::Layer)
        && g.storage == 0
        && g.stash == 0
        && g.scale_storage == 0
        && g.flags & !1 == 0
        && g.swish.is_none()
        && row_affine(g.columns, g.scale, (g.flags & 1 != 0).then_some(g.bias))
}

pub(super) fn compile(
    api: &Api,
    kind: &Kind,
    g: &Descriptor,
) -> Result<crate::drift::HostExecutable> {
    let mut builder = Builder::new(api)?;
    if builder.supports_subgroup() && builder.max_workgroup_x() >= 32 && fp32_rows(kind, g) {
        let shape = [1, 1, g.rows, g.columns];
        let mut ports = vec![
            (c"src", builder.float_input(shape)?),
            (c"gain", builder.float_input(g.scale)?),
        ];
        let bias = g.flags & 1 != 0;
        if bias {
            ports.push((c"bias", builder.float_input(g.bias)?));
        }
        let source = row_source(
            1,
            g.columns,
            f32::from_bits(g.epsilon_bits),
            g.scale,
            bias.then_some(g.bias),
        );
        let y =
            builder.named_shader_workgroup(ports, shape, [32, g.rows, 1], [32, 1, 1], &source)?;
        return builder.finish(&[y]);
    }
    if builder.supports_subgroup()
        && (g.storage == 1 || builder.supports_tensor_ops())
        && let Some(params) = packed_affine(kind, g)
    {
        let group = matches!(kind, Kind::Group { .. });
        let threads = if group { 256 } else { 32 };
        if builder.max_workgroup_x() >= threads && (!group || builder.max_workgroup_bytes() >= 64) {
            return packed_layer(builder, g, params, group, threads);
        }
    }
    let group = matches!(kind, Kind::Group { .. });
    let instance = matches!(kind, Kind::Instance);
    let layer = matches!(kind, Kind::Layer);
    let rms = matches!(kind, Kind::Rms { .. });
    let simplified = matches!(
        kind,
        Kind::Rms {
            simplified: true,
            ..
        }
    );
    let count = g.rows * g.columns;
    let mut x = builder.flat_float_input(count, format(g.storage))?;
    if let Some(add) = g.swish.and_then(|v| v.add) {
        let rhs = builder.flat_float_input(add.elements(g), format(g.storage))?;
        let shape = match add {
            Residual::Dense => g.input,
            Residual::Channel => [1, g.input[1], g.input[2], 1],
        };
        let lhs = builder.reshape(x, g.input)?;
        let rhs = builder.reshape(rhs, shape)?;
        let sum = broadcast(&mut builder, Binary::Add, lhs, rhs)?;
        x = round(&mut builder, sum, g.storage)?;
    }
    let x = builder.reshape(x, [1, 1, g.rows, g.columns])?;
    let compute = if (group || rms) && g.stash != g.storage {
        round(&mut builder, x, g.stash)?
    } else {
        x
    };
    let scale = builder.flat_float_input(g.scale.iter().product(), format(g.scale_storage))?;
    let scale = builder.reshape(scale, g.scale)?;
    let reduce_mean = |builder: &mut Builder<'_>, value| {
        let reduced = builder.reduce(value, ReductionPrimitive::Mean, 8)?;
        round(builder, reduced, g.stash)
    };
    let mean = if rms {
        None
    } else {
        Some(reduce_mean(&mut builder, compute)?)
    };
    let mut centered = if let Some(mean) = mean {
        let value = broadcast(&mut builder, Binary::Sub, compute, mean)?;
        round(&mut builder, value, g.stash)?
    } else {
        compute
    };
    if instance {
        let residual = reduce_mean(&mut builder, centered)?;
        centered = broadcast(&mut builder, Binary::Sub, centered, residual)?;
    }
    // Keep the specified intermediate rounding for low precision stash.
    // FP32 statistics can reuse the centered values, as in whole graphs.
    let raw_moments = group && g.stash != 0;
    let square_input = if raw_moments { compute } else { centered };
    let squares = builder.elementwise(
        Binary::Mul,
        square_input,
        square_input,
        square_input.shape(),
    )?;
    let squares = round(&mut builder, squares, g.stash)?;
    let mut variance = reduce_mean(&mut builder, squares)?;
    if raw_moments {
        let mean = mean.ok_or_else(|| failure("missing group mean"))?;
        let mean_square = builder.elementwise(Binary::Mul, mean, mean, mean.shape())?;
        let mean_square = round(&mut builder, mean_square, g.stash)?;
        let value = builder.elementwise(Binary::Sub, variance, mean_square, variance.shape())?;
        variance = round(&mut builder, value, g.stash)?;
    }
    let epsilon = builder.float_constant([1; 4], &[f32::from_bits(g.epsilon_bits)])?;
    let epsilon = round(&mut builder, epsilon, g.stash)?;
    let stable = broadcast(&mut builder, Binary::Add, variance, epsilon)?;
    let stable = round(&mut builder, stable, g.stash)?;
    let stddev = builder.unary(stable, UnaryPrimitive::Sqrt)?;
    let stddev = round(&mut builder, stddev, g.stash)?;
    let inverse = if layer || g.flags & 4 != 0 {
        let numerator = builder.float_constant([1; 4], &[1.0])?;
        let numerator = builder.tile(numerator, stddev.shape())?;
        Some(builder.elementwise(Binary::Div, numerator, stddev, stddev.shape())?)
    } else {
        None
    };
    let normalized = if layer {
        broadcast(
            &mut builder,
            Binary::Mul,
            centered,
            inverse.ok_or_else(|| failure("missing inverse standard deviation"))?,
        )?
    } else {
        let divided = broadcast(&mut builder, Binary::Div, centered, stddev)?;
        round(&mut builder, divided, g.stash)?
    };
    let round_affine = |builder: &mut Builder<'_>, value| {
        if instance || simplified {
            Ok(value)
        } else {
            round(builder, value, g.scale_storage)
        }
    };
    let normalized = builder.reshape(normalized, g.input)?;
    let normalized = round_affine(&mut builder, normalized)?;
    let mut y = broadcast(&mut builder, Binary::Mul, normalized, scale)?;
    if g.flags & 1 != 0 {
        let bias = builder.flat_float_input(g.bias.iter().product(), format(g.storage))?;
        let bias = builder.reshape(bias, g.bias)?;
        let scaled = round_affine(&mut builder, y)?;
        y = broadcast(&mut builder, Binary::Add, scaled, bias)?;
    }
    let flat = |builder: &mut Builder<'_>, value, len, storage| {
        let value = builder.reshape(value, [1, 1, 1, len])?;
        if let Some(format) = format(storage) {
            builder.cast_float16_words(value, len, format, false)
        } else {
            Ok(value)
        }
    };
    let y = flat(
        &mut builder,
        y,
        count,
        if simplified {
            g.storage
        } else {
            g.scale_storage
        },
    )?;
    let y = if let Some(Swish { alpha: bits, .. }) = g.swish {
        crate::elementary_contrib::packed_swish(&mut builder, y, g.storage, bits)?
    } else {
        y
    };
    let mut outputs = vec![y];
    for (flag, value) in [(2, mean), (4, inverse)] {
        if g.flags & flag != 0 {
            let value =
                value.ok_or_else(|| failure("missing requested normalization statistic"))?;
            outputs.push(flat(&mut builder, value, g.rows, g.stat_storage)?);
        }
    }
    builder.finish(&outputs)
}
