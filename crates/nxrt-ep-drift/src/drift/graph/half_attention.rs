//! Sequence-first and head-first attention over flat pairs of FP16 or BF16 elements.
//! Each group streams the KV head for one query or a tile of eight queries.
use super::*;
use crate::attention::AttentionSpec;

pub(super) fn is_half(g: &Graph, node: &Node) -> bool {
    node.op_type == "Attention"
        && node
            .input_values()
            .next()
            .is_some_and(|q| matches!(g.value(q).dtype(), DataType::Float16 | DataType::BFloat16))
}

pub(super) fn admits(g: &Graph, node: &Node) -> bool {
    let [Some(q), Some(_), Some(_), past @ ..] = node.inputs() else {
        return false;
    };
    let cached = matches!(past, [None, Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_), Some(_), Some(_)]);
    if !(cached || past.is_empty() && matches!(node.outputs(), [Some(_)])) {
        return false;
    };
    if !is_half(g, node) || node.has_runtime_artifact() || !node.overload.is_empty() {
        return false;
    }
    let Some(rank) = AttentionSpec::parse(node, g.effective_opset(node).unwrap_or(0))
        .and_then(|spec| spec.data_rank())
    else {
        return false;
    };
    let dtype = g.value(*q).dtype();
    let port = |id, rank| {
        g.value(id).dtype() == dtype && g.value(id).tensor_shape().is_some_and(|s| s.len() == rank)
    };
    node.input_values()
        .take(3)
        .chain(node.output_values().take(1))
        .all(|id| port(id, rank))
        && node
            .input_values()
            .skip(3)
            .chain(node.output_values().skip(1))
            .all(|id| port(id, 4))
}

// Short queries leave only a handful of SIMD groups busy. Partition
// long key axes until each group has at least 32 positions or the grid
// already supplies enough groups. Cap scratch at 2048 * (256 + 2) floats.
fn key_splits(rows: i32, keys: i32, vd: i32) -> i32 {
    if keys < 256 || vd > 512 {
        return 1;
    }
    let groups = if vd > 256 { 1024 } else { 2048 };
    (groups / rows).clamp(1, 128).min(keys / 32)
}

// Bound the number of live 8-column fragments per SIMD group to 24.
// The cooperative variant needs at most 24 KiB for rows plus 32 factors.
const MAX_TILED_WIDTH: i32 = 192;

// One SIMD group can own all 512 values without repeating the dot
// products. Require enough independent rows to cover the extra registers.
fn wide_prefill(geometry: [i32; 16]) -> bool {
    let [
        batch,
        heads,
        _,
        queries,
        keys,
        _,
        width,
        vd,
        _,
        _,
        _,
        _,
        _,
        window,
        ..,
    ] = geometry;
    width == 512
        && vd == 512
        && window <= 0
        && queries >= 256
        && keys >= 256
        && batch * heads * queries >= 4096
}

// Dense, noncausal attention only. Preserve the ordered reduction for
// decode, cache writes, masking, clipping and fewer than eight queries.
fn can_tile(geometry: [i32; 16]) -> bool {
    let [_, _, _, q, k, past, d, v, flags, _, cap, _, _, window, ..] = geometry;
    flags & !4 == 0
        && past == 0
        && f32::from_bits(cap as u32) == 0.
        && window <= 0
        && q >= 8
        // A short bank cannot amortize a wide accumulator or a
        // mostly empty second query tile. Keep those on row reductions.
        && (k >= 32 || (k >= 8 && (d <= 64 || (d <= 80 && q >= 12 && k >= 12))))
        && d == v
        && (8..=MAX_TILED_WIDTH).contains(&d)
        && d % 8 == 0
}

// Keep small tiles independent. Reuse the score slab when separate
// allocations for 32x32 probabilities, output rows and 32 scale factors
// would exceed 16 KiB. The final pv barrier precedes acc.store.
fn reuse_scores(width: i32) -> bool {
    width >= 96
}

// Require four full tiles before paying for up to three spare SIMD
// groups. For narrow heads prefer independent tiles on short sequences.
// Wide heads fall back to row reductions, so share V after four tiles.
// Keep smaller reductions in their original order for short key axes.
fn cooperative_pv(geometry: [i32; 16], bytes: u32) -> bool {
    let [_, _, _, queries, keys, _, width, ..] = geometry;
    (40..=MAX_TILED_WIDTH).contains(&width)
        && width % 8 == 0
        && keys >= 32
        && (queries % 32 == 0 || queries >= 128)
        && (keys >= 512 || queries >= if width > 128 { 128 } else { 256 })
        && bytes >= (32 * width as u32 + 32) * 4 + if reuse_scores(width) { 0 } else { 4096 }
}

// Wide heads need the cooperative product. The independent variant
// keeps one FP32 accumulator per eight columns live in every SIMD group,
// increasing peak Metal memory for short, batched sequences.
fn tile_threads(width: i32, cooperative: bool) -> Option<u32> {
    if cooperative {
        Some(128)
    } else if width <= 128 {
        Some(32)
    } else {
        None
    }
}

const LONG_TILE_BYTES: u32 = 32 * (128 + 1) * 4;

// A split accumulator stores full tiles directly. Compact heads can
// reuse the score slab to write only the valid part of a final tile.
pub(crate) fn dense_float_tiles(
    [heads, kv_heads, queries, keys, width]: [i32; 5],
    bytes: u32,
) -> bool {
    // Medium rows fit in the existing 32x128 score slab after the PV
    // barrier. Each lane stores pairs from one quarter of a row.
    // One full key tile amortizes packing for long 64-wide queries.
    // Shorter queries and wider heads still require two key tiles.
    let shared = (64..=128).contains(&width)
        && width % 8 == 0
        && queries >= 256
        && (keys >= 256 || (width == 64 && queries >= 1024 && keys >= 128));
    let direct = width == 512 && queries % 32 == 0 && queries >= 1024 && keys >= 1024;
    if !(direct || shared)
        || bytes < LONG_TILE_BYTES
        || heads <= 0
        || kv_heads <= 0
        || heads % kv_heads != 0
    {
        return false;
    }
    for (count, len) in [(heads, queries), (kv_heads, keys)] {
        if count
            .checked_mul(len)
            .and_then(|rows| rows.checked_mul(width))
            .is_none()
        {
            return false;
        }
    }
    true
}

pub(crate) fn dense_float_source(shape: [i32; 5], bytes: u32) -> Option<(String, u32)> {
    if !dense_float_tiles(shape, bytes) {
        return None;
    }
    let [heads, kv_heads, queries, keys, width] = shape;
    let geometry = [
        1, heads, kv_heads, queries, keys, 0, width, width, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    Some(tiled_source(geometry, 1., "float", true, bytes))
}

// A SIMD group owns eight queries for one head. Reuse each K/V block
// across the queries, keeping the online softmax and both sums in FP32.
fn tiled_source(
    geometry: [i32; 16],
    scale: f32,
    elem: &str,
    cooperative: bool,
    bytes: u32,
) -> (String, u32) {
    let [_, heads, kv_heads, queries, keys, _, width, _, flags, ..] = geometry;
    let seq = flags & 4 != 0;
    let q_stride = if seq { heads } else { 1 };
    let kv_stride = if seq { kv_heads } else { 1 };
    let ratio = heads / kv_heads;
    let blocks = width / 8;
    // Four SIMD groups share both products when the 32x128 FP32 score
    // slab and 32 row factors fit. The output reuses the same space
    // after the final PV barrier. Short banks keep the smaller kernel.
    // The independent kernel must reduce the same key windows so
    // changing the query batch cannot change half rounding.
    // Dense FP32 always uses the cooperative 128-key product. Keep
    // the half-precision window independent of the FP32 tuning threshold.
    let long = elem == "float" || (width >= 40 && keys >= 512 && bytes >= LONG_TILE_BYTES);
    let groups = if cooperative { 4 } else { 1 };
    let stride = if long { 128 } else { 32 };
    let lane_keys = stride / 4;
    let vectors = lane_keys / 4;
    // Slide a short bank's last 8-key load back into bounds and mask
    // its repeated prefix before taking the row maximum.
    let window = (keys.min(stride) + 7) / 8 * 8;
    let (fragment, masked) = if keys < window {
        let first = window - 8;
        let end = first + window - keys;
        (
            format!("min(j, {})", keys - 8),
            format!("col+i*4+j>={first} && col+i*4+j<{end}"),
        )
    } else {
        ("start+j".to_owned(), "start+col+i*4+j<offset".to_owned())
    };
    let start = if keys < 32 {
        "0".to_owned()
    } else {
        format!("{keys} % {stride} == 0 ? offset : min(offset, {keys}-{stride})")
    };
    let score = format!("score4[i]*{scale:e}f");
    let score = if window < 32 {
        format!("col < {window} ? {score} : float4(-INFINITY)")
    } else {
        score
    };
    let tile = groups * 8;
    let direct = elem == "float" && width == 512;
    let reuse = !direct && cooperative && (reuse_scores(width) || long);
    let columns = if reuse { width.max(stride) } else { stride };
    let tiles = 1 + (queries - 1) / tile;
    let q_base = if seq {
        format!("(b * {queries} + pos) * {heads} + h")
    } else {
        format!("bh * {queries} + pos")
    };
    let kv_base = if seq {
        format!("b * {keys} * {kv_heads} + h / {ratio}")
    } else {
        format!("(bh / {ratio}) * {keys}")
    };
    let (init, update, finish) = if cooperative {
        // A single 32x512 cooperative accumulator produced non-finite values
        // on M5. Share one score tile across two 32x256 value products.
        let (product_width, init_tail, update_tail) = if direct {
            (
                width / 2,
                "\n  auto upper = acc;",
                format!(
                    r#"
    for (int i=0; i<upper.get_capacity(); ++i) {{
      if (upper.is_valid_element(i)) upper[i] *= factor[upper.get_multidimensional_index(i)[1]];
    }}
    auto high = bank.slice({offset}, start);
    pv.run(probs, high, upper);"#,
                    offset = width / 2
                ),
            )
        } else {
            (width, "", String::new())
        };
        // Each SIMD group keeps its eight query rows. Only the probability
        // times value product spans the workgroup. Read V in its original
        // precision with FP32 probabilities and accumulators. In sequence-first
        // layout the bank starts at the batch boundary, not the selected head.
        let rows = if reuse {
            "threadgroup float* rows = slab;".to_owned()
        } else {
            format!("alignas(16) threadgroup float rows[32*{width}];")
        };
        let column = if seq {
            format!("(h / {ratio}) * {width}")
        } else {
            "0".to_owned()
        };
        (
            format!(
                r#"
  threadgroup float factor[32];
  int column = {column};
  auto bank = tensor<device {elem}, dextents<int32_t,2>, tensor_inline>(
      v - column, dextents<int32_t,2>({kv_stride} * {width}, {keys}));
  auto probs = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(slab, dextents<int32_t,2>({stride},32));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(32,{product_width},{stride},false,false,false,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> pv;
  auto acc = pv.get_destination_cooperative_tensor<decltype(probs),decltype(bank),float>();
  for (int i=0; i<acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }}{init_tail}"#
            ),
            format!(
                r#"
    if (col == 0) factor[tid/4] = decay;
    ucl::SyncThreads<WorkGroup, Local>();
    for (int i=0; i<acc.get_capacity(); ++i) {{
      if (acc.is_valid_element(i)) acc[i] *= factor[acc.get_multidimensional_index(i)[1]];
    }}{update_tail}
    auto values = bank.slice(column, start);
    pv.run(probs, values, acc);
    ucl::SyncThreads<WorkGroup, Local>();"#
            ),
            if direct {
                // Every row belongs to this group. Normalize directly in the
                // accumulator so the 32 x width output never needs shared memory.
                format!(
                    r#"
  if (col == 0) factor[tid/4] = norm;
  ucl::SyncThreads<WorkGroup, Local>();
  for (int i=0; i<acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) acc[i] /= factor[acc.get_multidimensional_index(i)[1]];
  }}
  auto result = tensor<device float, dextents<int32_t,2>, tensor_inline>(
      out - sg*8*{width}, dextents<int32_t,2>({width},32));
  for (int i=0; i<upper.get_capacity(); ++i) {{
    if (upper.is_valid_element(i)) upper[i] /= factor[upper.get_multidimensional_index(i)[1]];
  }}
  auto piece2 = result.slice({product_width}, 0);
  upper.store(piece2);
  auto piece = result.slice(column, 0);
  acc.store(piece);"#
                )
            } else {
                format!(
                    r#"
  // Normalize the FP32 output rows before storing.
  {rows}
  auto result = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(rows, dextents<int32_t,2>({width},32));
  acc.store(result);
  ucl::SyncThreads<WorkGroup, Local>();
  if (pos + row < requested) return;
  for (int i=0; i<{width}/4; i+=2) {{
    float2 a = *reinterpret_cast<threadgroup float2*>(rows+tid*({width}/4)+i);
    *reinterpret_cast<device {elem}2*>(out+row*{q_stride}*{width}+(lane%4)*({width}/4)+i) = {elem}2(a/norm);
  }}"#
                )
            },
        )
    } else {
        (
            format!(
                r#"  // Recover the source lane for each matrix element once, without
  // assuming a particular SIMD matrix layout.
  scores[lane] = float((lane/8)*4);
  scores[32+lane] = float((lane/8+4)*4);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 source;
  simdgroup_load(source, scores, 8);
  ushort src0=ushort(source.thread_elements()[0]);
  ushort src1=ushort(source.thread_elements()[1]);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 acc[{blocks}];
  #pragma unroll
  for (int d=0; d<{blocks}; ++d) acc[d] = simdgroup_float8x8(0.0f);
"#
            ),
            format!(
                r#"    // The four lanes for each row now agree. Broadcast the row's
    // decay directly to the two accumulator elements owned by this lane.
    float f0 = simd_shuffle(decay,src0);
    float f1 = simd_shuffle(decay,src1);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int d=0;d<{blocks};++d) {{
      acc[d].thread_elements()[0]*=f0;
      acc[d].thread_elements()[1]*=f1;
    }}
    #pragma unroll
    for(int j=0;j<{window};j+=8) {{
      simdgroup_float8x8 prob;
      simdgroup_load(prob,scores+j,{stride});
      #pragma unroll
      for(int d=0;d<{blocks};++d) {{
        simdgroup_{elem}8x8 val;
        simdgroup_load(val,v+({fragment})*{kv_stride}*{width}+d*8,{kv_stride}*{width});
        simdgroup_float8x8 vf;
        vf.thread_elements()[0]=float(val.thread_elements()[0]);
        vf.thread_elements()[1]=float(val.thread_elements()[1]);
        simdgroup_multiply_accumulate(acc[d],prob,vf,acc[d]);
      }}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);
"#
            ),
            format!(
                r#"  float den0 = simd_shuffle(norm,src0);
  float den1 = simd_shuffle(norm,src1);
  #pragma unroll
  for(int d=0;d<{blocks};++d) {{
    simdgroup_{elem}8x8 result;
    result.thread_elements()[0]={elem}(acc[d].thread_elements()[0]/den0);
    result.thread_elements()[1]={elem}(acc[d].thread_elements()[1]/den1);
    if (requested == pos) {{
      simdgroup_store(result,out+d*8,{q_stride}*{width});
    }} else {{
      // Reuse the obsolete score tile to address rows independently of
      // the SIMD matrix layout. The overlapping prefix already has a writer.
      threadgroup {elem}* tail = reinterpret_cast<threadgroup {elem}*>(scores);
      simdgroup_store(result,tail,8);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (pos + row >= requested) {{
        *reinterpret_cast<device {elem}2*>(out+row*{q_stride}*{width}+d*8+col/4) =
            *reinterpret_cast<threadgroup {elem}2*>(tail+lane*2);
      }}
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}"#
            ),
        )
    };
    let (operands, qinit, dot) = if long {
        // A static reduction width must be divisible by 16. Explicit
        // strides let the dynamic case read exactly one head, including
        // sequence-first GQA, without staging or padding either operand.
        let inner = if width % 16 == 0 {
            width.to_string()
        } else {
            "mpp::tensor_ops::dynamic_length_v<int>".to_owned()
        };
        let product = if cooperative {
            String::new()
        } else {
            format!(
                "  auto probs = tensor<threadgroup float, dextents<int32_t,2>, tensor_inline>(slab, dextents<int32_t,2>({stride},{tile}));"
            )
        };
        (
            String::new(),
            format!(
                r#"
{product}
  using Inputs = tensor<device {elem}, dextents<int32_t,2>, tensor_inline>;
  auto qs = Inputs(reinterpret_cast<device {elem}*>(args.query.GetHandle()) + qi - sg*8*{q_stride}*{width},
      dextents<int32_t,2>({width},{tile}), array<int,2>{{1,{q_stride}*{width}}});
  auto keys = Inputs(reinterpret_cast<device {elem}*>(args.key.GetHandle()) + ki,
      dextents<int32_t,2>({width},{keys}), array<int,2>{{1,{kv_stride}*{width}}});
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor({tile},{stride},{inner},false,true,false,mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<{groups}>> qk;
"#
            ),
            r#"
    auto ks = keys.slice(0, start);
    qk.run(qs, ks, probs);
    ucl::SyncThreads<WorkGroup, Local>();
"#
            .to_owned(),
        )
    } else {
        (
            format!(
                r#"  device const {elem}* q = reinterpret_cast<device const {elem}*>(args.query.GetHandle()) + qi;
  device const {elem}* k = reinterpret_cast<device const {elem}*>(args.key.GetHandle()) + ki;
"#
            ),
            format!(
                r#"  simdgroup_{elem}8x8 query_tile[{blocks}];
  #pragma unroll
  for (int d=0; d<{blocks}; ++d) {{
    simdgroup_load(query_tile[d], q+d*8, {q_stride}*{width});
  }}
"#
            ),
            format!(
                r#"    #pragma unroll
    for (int j=0; j<{window}; j+=8) {{
      simdgroup_float8x8 dot = simdgroup_float8x8(0.0f);
      #pragma unroll
      for (int d=0; d<{blocks}; ++d) {{
        simdgroup_{elem}8x8 kt;
        simdgroup_load(kt,k+({fragment})*{kv_stride}*{width}+d*8,{kv_stride}*{width},ulong2(0),true);
        simdgroup_multiply_accumulate(dot,query_tile[d],kt,dot);
      }}
      simdgroup_store(dot,scores+j,{stride});
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);
"#
            ),
        )
    };
    // Shared QK requires 32 contiguous rows, so slide the last workgroup
    // as a unit. The store guard suppresses rows owned by its predecessor.
    let positions = if long && cooperative {
        format!(
            "  int requested = (tile_id % {tiles}) * 32;\n  int pos = min(requested, {queries}-32) + sg*8;"
        )
    } else {
        format!(
            r#"  int requested = (tile_id % {tiles}) * {tile} + sg * 8;
  // Slide the last partial group back into bounds. All groups participate
  // through the final barrier. Only newly requested rows are written.
  int pos = {queries} % {tile} == 0 ? requested : min(requested, {queries}-8);"#
        )
    };
    // Preserve existing short-kernel cache keys.
    let score_count = if long { "32" } else { "eight" };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  int tile_id = ucl::GetGroupId<1>();
  int bh = tile_id / {tiles};
  int b = bh / {heads}, h = bh % {heads};
  int tid = ucl::GetLocalId<0>();
  int sg = tid / 32;
{positions}
  int lane = tid % 32;
  int row = lane >> 2, col = (lane & 3) * {lane_keys};
  int qi = ({q_base}) * {width};
  int ki = ({kv_base}) * {width};
{operands}  device {elem}* v = reinterpret_cast<device {elem}*>(args.value.GetHandle()) + ki;
  device {elem}* out = reinterpret_cast<device {elem}*>(args.output.GetHandle()) + qi;
  alignas(16) threadgroup float slab[{tile}*{columns}];
  threadgroup float* scores = slab + sg * 8 * {stride};
{qinit}{init}
  float peak = -INFINITY, norm = 0.0f;
  for (int offset=0; offset<{keys}; offset+={stride}) {{
    // Slide the final block back into bounds. Ignore the keys already
    // included in the previous block before computing the maximum.
    int start = {start};
{dot}    // Each lane owns {score_count} consecutive scores. Vectorize the transfers
    // but keep the scalar maximum and sum in their original order.
    threadgroup float4* score4 = reinterpret_cast<threadgroup float4*>(scores + row*{stride} + col);
    float4 p[{vectors}];
    float next = peak;
    #pragma unroll
    for (int i=0;i<{vectors};++i) {{
      p[i] = {score};
      #pragma unroll
      for(int j=0;j<4;++j) {{
        if ({masked}) p[i][j]=-INFINITY;
        next=max(next,p[i][j]);
      }}
    }}
    next=max(next,simd_shuffle_xor(next,1));
    next=max(next,simd_shuffle_xor(next,2));
    float decay=exp(peak-next);
    float mass=0.0f;
    #pragma unroll
    for(int i=0;i<{vectors};++i) {{
      float4 w=exp(p[i]-next);
      #pragma unroll
      for(int j=0;j<4;++j) mass+=w[j];
      score4[i]=w;
    }}
    mass+=simd_shuffle_xor(mass,1);
    mass+=simd_shuffle_xor(mass,2);
    norm=fma(norm,decay,mass);
    peak=next;
{update}
  }}
{finish}
}}
"#
    );
    (source, tiles as u32)
}

pub(super) fn emit(
    g: &Graph,
    node: &Node,
    spec: &AttentionSpec,
    shapes: &[Vec<usize>],
    inputs: &[Value],
    builder: &mut Builder,
    subgroup: bool,
) -> Result<Vec<Value>> {
    let fail = || {
        unsupported(
            node,
            "expected matching dense [B,H,S,D] or [B,S,H*D] half-precision Q/K/V with grouped heads and compatible output",
        )
    };
    let ([query, key, value, extra @ ..], [Some(output), ..]) = (inputs, node.outputs()) else {
        return Err(fail());
    };
    let cache = matches!(node.inputs(), [Some(q),Some(k),Some(v),Some(mask),Some(pk),Some(pv)]
        if g.value(*mask).dtype() == DataType::Bool
            && [q,k,v,pk,pv,output].iter().all(|&&id|g.value(id).dtype()==g.value(*output).dtype())
            && matches!(g.value(*output).dtype(),DataType::Float16|DataType::BFloat16));
    if !(cache || admits(g, node)) {
        return Err(fail());
    }
    let (geometry, expected) = spec.packed_geometry(shapes).ok_or_else(fail)?;
    let [
        batch,
        heads,
        kv_heads,
        queries,
        keys,
        past,
        width,
        vd,
        flags,
        scale,
        cap,
        _,
        _,
        window,
        lookahead,
        _,
    ] = geometry;
    let packed = |v: &Value, shape: &[usize]| {
        v.shape() == [1, 1, 1, shape.iter().product::<usize>().div_ceil(2) as i32]
    };
    if logical_shape(g, *output)? != expected
        || !inputs[..3].iter().zip(shapes).all(|(v, s)| packed(v, s))
    {
        return Err(fail());
    }
    let mut outputs = vec![];
    let mut extra = extra;
    // Build the exact ONNX presents once. They are always head-major, even
    // for sequence-first projections. The bucket path publishes deltas instead.
    if flags & 2 != 0 {
        if !matches!((past, extra.len()), (0, 0) | (1.., 2)) {
            return Err(fail());
        }
        for (i, delta, depth) in [(0, key, width), (1, value, vd)] {
            let id = node.outputs()[1 + i].ok_or_else(fail)?;
            let shape = [batch, kv_heads, past + keys, depth].map(|x| x as usize);
            if logical_shape(g, id)? != shape {
                return Err(fail());
            }
            outputs.push(half_layout::present(
                builder,
                extra.get(i),
                delta,
                shape,
                keys as usize,
                flags & 4 != 0,
                tensor(g, id)?,
            )?);
        }
        extra = &[];
    }
    // Both materialized presents and separate history use the same
    // absolute right edge. Subtract the suffix hidden at each query.
    let total = past + keys;
    let end = if flags & 1 != 0 {
        format!("{total} - max(0, {} - pos)", keys - 1 - lookahead)
    } else {
        total.to_string()
    };
    let (key, value, keys, history_len) = match outputs.as_slice() {
        [k, v] => (k, v, past + keys, 0),
        _ => (key, value, keys, past),
    };
    let rows = batch * heads * queries;
    let elem = if g.value(*output).dtype() == DataType::Float16 {
        "half"
    } else {
        "bfloat"
    };
    let parallel = subgroup && builder.supports_x_workgroup(32)?;
    let lanes = if parallel { 32 } else { 1 };
    let sum = if parallel {
        "score = simd_sum(score);"
    } else {
        ""
    };
    let scale = node
        .attr("scale")
        .and_then(|a| a.as_float())
        .unwrap_or(f32::from_bits(scale as u32));
    let cap = f32::from_bits(cap as u32);
    let clip = if cap > 0. {
        format!("score = {cap:e}f * tanh(score / {cap:e}f);")
    } else {
        String::new()
    };
    let begin = if window > 0 {
        format!("max(0, pos + {past} + 1 - {window})")
    } else {
        "0".into()
    };
    let padding = if rows * vd % 2 == 1 {
        format!(
            "if (row == {} && lane == 0 && first == 0) out[{}] = {elem}(0);",
            rows - 1,
            rows * vd
        )
    } else {
        String::new()
    };
    // A materialized present is always head-major. A new block keeps the
    // query layout. Only the latter can have interleaved KV heads.
    let sequence_first = flags & 4 != 0;
    let (position, head) = if sequence_first {
        (
            format!("(row / {heads}) % {queries}"),
            format!(
                "(row / {heads} / {queries}) * {kv_heads} + (row % {heads}) / {}",
                heads / kv_heads
            ),
        )
    } else {
        (
            format!("row % {queries}"),
            format!("row / {queries} / {}", heads / kv_heads),
        )
    };
    let (base, stride) = if sequence_first && outputs.is_empty() {
        (
            format!(
                "(row / {heads} / {queries}) * {keys} * {kv_heads} + (row % {heads}) / {}",
                heads / kv_heads
            ),
            kv_heads,
        )
    } else {
        (format!("({head}) * {keys}"), 1)
    };
    let mut bindings = vec![(c"query", query), (c"key", key), (c"value", value)];
    let tile =
        if parallel && extra.is_empty() && can_tile(geometry) && builder.supports_tensor_ops()? {
            let bytes = builder.max_workgroup_bytes()?;
            let cooperative =
                cooperative_pv(geometry, bytes) && builder.supports_x_workgroup(128)?;
            tile_threads(width, cooperative).map(|threads| (threads, bytes))
        } else {
            None
        };
    if let Some((threads, bytes)) = tile {
        let (source, tiles) = tiled_source(geometry, scale, elem, threads == 128, bytes);
        // SAFETY: query tiles slide back into bounds as a unit for shared QK,
        // or eight rows at a time otherwise. Packed geometry bounds all head
        // strides, key fragments and output rows.
        return unsafe {
            builder.shader(
                &source,
                &bindings,
                &[(c"output", tensor(g, *output)?)],
                Some([threads, (batch * heads) as u32 * tiles, 1]),
                Some([threads, 1, 1]),
            )
        };
    }
    // Private read-only cache specialization. Only the valid prefix and
    // the newly projected rows participate in the online softmax.
    let (history, select) = match extra {
        [] => (
            String::new(),
            format!(
                "int index = base + i * {stride}; device const {elem}* key_data = k; device const {elem}* value_data = v;"
            ),
        ),
        [mask, pk, pv]
            if flags & !5 == 0
                && packed(pk, &shapes[4])
                && packed(pv, &shapes[5])
                && window <= 0
                && past > 0
                && shapes[3] == [1, (past + keys) as usize]
                && mask.shape() == [1, 1, 1, past + keys] =>
        {
            bindings.extend([(c"valid", mask), (c"pk", pk), (c"pv", pv)]);
            let history = format!(
                r#"
  device const {elem}* pk = reinterpret_cast<device const {elem}*>(args.pk.GetHandle());
  device const {elem}* pv = reinterpret_cast<device const {elem}*>(args.pv.GetHandle());
  int head = {head};
"#
            );
            let select = format!(
                r#"
    if (args.valid.Read(0, 0, i >> 2, 0)[i & 3] == 0) continue;
    int index = i < {past} ? head * {past} + i : base + (i - {past}) * {stride};
    device const {elem}* key_data = i < {past} ? pk : k;
    device const {elem}* value_data = i < {past} ? pv : v;
"#
            );
            (history, select)
        }
        _ => return Err(fail()),
    };
    let splits = if parallel
        && (flags & 1 == 0 || history_len > 0 || (queries == 1 && past > 0 && vd > 256))
        && window <= 0
    {
        key_splits(rows, history_len + keys, vd)
    } else {
        1
    };
    // A split must cover the entire value head in one pass. Keep the
    // smaller register footprint for low occupancy and scalar devices.
    let full_head = splits > 1 || (parallel && wide_prefill(geometry));
    let chunks = ((vd - 1) / lanes + 1).min(if full_head { 16 } else { 8 });
    let tile = chunks * lanes;
    let tiles = (vd - 1) / tile + 1;
    let (out_type, group, store, target) = if splits == 1 {
        (
            elem,
            format!("int first = ucl::GetGroupId<2>() * {tile};"),
            format!(
                r#"
  for (int j = 0; j < {chunks}; ++j) {{
    int d = first + lane + j * {lanes};
    if (d < {vd}) out[row * {vd} + d] = {elem}(acc[j] / norm);
  }}
  {padding}
"#
            ),
            tensor(g, *output)?,
        )
    } else {
        let stride = vd + 2;
        let span = (history_len + keys - 1) / splits + 1;
        let group = format!(
            r#"
  int first = 0;
  int split = ucl::GetGroupId<2>();
  int offset = (row * {splits} + split) * {stride};
  int lo = split * {span};
  int hi = lo + min({span}, {end} - lo);
"#
        );
        let store = format!(
            r#"
  if (lane == 0) {{
    out[offset] = peak;
    out[offset + 1] = norm;
  }}
  for (int j = 0; j < {chunks}; ++j) {{
    int d = lane + j * {lanes};
    if (d < {vd}) out[offset + 2 + d] = acc[j];
  }}
"#
        );
        (
            "float",
            group,
            store,
            Tensor::new([1, 1, 1, rows * splits * stride], Scalar::F32)?,
        )
    };
    let (begin, end) = if splits > 1 {
        ("lo".to_string(), "hi".to_string())
    } else {
        (begin, end)
    };
    // Overlap independent key and value reads across a small block. Keep
    // the online softmax in key order, with at most 32 half values per lane.
    let block = if !full_head {
        1
    } else if chunks > 8 {
        2
    } else {
        4
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  device const {elem}* q = reinterpret_cast<device const {elem}*>(args.query.GetHandle());
  device const {elem}* k = reinterpret_cast<device const {elem}*>(args.key.GetHandle());
  device const {elem}* v = reinterpret_cast<device const {elem}*>(args.value.GetHandle());
  device {out_type}* out = reinterpret_cast<device {out_type}*>(args.output.GetHandle());
  int row = ucl::GetGroupId<1>();
  int lane = ucl::GetLocalId<0>();
  int pos = {position};
  {group}
  int base = {base};
  {history}
  float acc[{chunks}] = {{0}};
  float peak = -INFINITY, norm = 0.0f;
  int end = {end};
  for (int start = {begin}; start < end; start += min({block}, end - start)) {{
    float scores[{block}];
    {elem} values[{block}][{chunks}];
    bool live[{block}];
    for (int slot = 0; slot < {block}; ++slot) {{
      live[slot] = false;
      if (slot >= end - start) continue;
      int i = start + slot;
      {select}
      live[slot] = true;
      float score = 0.0f;
      for (int d = lane; d < {width}; d += {lanes})
        score = fma(float(q[row * {width} + d]), float(key_data[index * {width} + d]), score);
      {sum}
      score *= {scale:e}f;
      {clip}
      scores[slot] = score;
      for (int j = 0; j < {chunks}; ++j) {{
        int d = first + lane + j * {lanes};
        if (d < {vd}) values[slot][j] = value_data[index * {vd} + d];
      }}
    }}
    for (int slot = 0; slot < {block}; ++slot) {{
      if (!live[slot]) continue;
      float score = scores[slot];
      float next = max(peak, score);
      float decay = exp(peak - next);
      float weight = exp(score - next);
      norm = fma(norm, decay, weight);
      peak = next;
      for (int j = 0; j < {chunks}; ++j) {{
        int d = first + lane + j * {lanes};
        if (d < {vd}) acc[j] = fma(weight, float(values[slot][j]), acc[j] * decay);
      }}
    }}
  }}
  {store}
}}
"#
    );
    // SAFETY: Each group owns one output tile or one FP32 partial.
    // Splitting requires a single value tile and bounds rows * splits
    // to 2048. Each partial stores two scalars plus vd accumulators.
    let results = unsafe {
        builder.shader(
            &source,
            &bindings,
            &[(c"output", target)],
            Some([lanes as u32, rows as u32, (tiles * splits) as u32]),
            Some([lanes as u32, 1, 1]),
        )
    }?;
    if splits == 1 {
        outputs.insert(0, results[0].clone());
        return Ok(outputs);
    }
    // Rescale unnormalized partials to the global maximum. An entirely
    // masked split contributes zero, including when its peak is -infinity.
    let stride = vd + 2;
    // Give each SIMD group a disjoint value stripe. Share the maximum
    // across lanes but retain the ordered sum across partials per element.
    let merge = format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGroupId<1>();
  int lane = ucl::GetLocalId<0>();
  int first = ucl::GetGroupId<2>() * {lanes};
  device const float* parts = reinterpret_cast<device const float*>(args.parts.GetHandle()) + row * {splits} * {stride};
  device {elem}* out = reinterpret_cast<device {elem}*>(args.output.GetHandle());
  float peak = -INFINITY;
  for (int i = lane; i < {splits}; i += {lanes}) peak = max(peak, parts[i * {stride}]);
  peak = simd_max(peak);
  int d = first + lane;
  float acc = 0.0f;
  float norm = 0.0f;
  for (int i = 0; i < {splits}; ++i) {{
    int offset = i * {stride};
    if (parts[offset + 1] == 0.0f) continue;
    float weight = exp(parts[offset] - peak);
    norm = fma(weight, parts[offset + 1], norm);
    if (d < {vd}) acc = fma(weight, parts[offset + 2 + d], acc);
  }}
  if (d < {vd}) out[row * {vd} + d] = {elem}(acc / norm);
  {padding}
}}
"#
    );
    // SAFETY: each group reads its own splits and writes a disjoint output stripe.
    let merged = unsafe {
        builder.shader(
            &merge,
            &[(c"parts", &results[0])],
            &[(c"output", tensor(g, *output)?)],
            Some([lanes as u32, rows as u32, chunks as u32]),
            Some([lanes as u32, 1, 1]),
        )
    }?;
    outputs.insert(0, merged[0].clone());
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, compute_contiguous_strides, static_shape};

    fn graph(dtype: DataType, dims: [usize; 7], causal: bool, sequence_first: bool) -> Graph {
        let [b, h, kv, s, t, d, v] = dims;
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let layout = |[batch, heads, seq, width]: [usize; 4]| {
            if sequence_first {
                static_shape([batch, seq, heads * width])
            } else {
                static_shape([batch, heads, seq, width])
            }
        };
        let inputs = [[b, h, s, d], [b, kv, t, d], [b, kv, t, v]]
            .map(|shape| g.create_value(dtype, layout(shape)));
        let out = g.create_value(dtype, layout([b, h, s, v]));
        let mut node = Node::new(NodeId(0), "Attention", inputs.map(Some).to_vec(), vec![out]);
        if sequence_first {
            node.attributes
                .insert("q_num_heads".into(), Attribute::Int(h as i64));
            node.attributes
                .insert("kv_num_heads".into(), Attribute::Int(kv as i64));
        }
        if causal {
            node.attributes
                .insert("is_causal".into(), Attribute::Int(1));
            node.attributes
                .insert("left_window_size".into(), Attribute::Int(1));
            node.attributes
                .insert("softcap".into(), Attribute::Float(2.0));
        }
        g.set_inputs(inputs.to_vec());
        g.set_outputs(vec![out]);
        g.insert_node(node);
        g
    }

    #[test]
    fn compact_float_tiles_allow_partial_queries_but_require_the_shared_slab() {
        let width = 128;
        let shape = [4, 2, 1025, 1027, width];
        let (_, tiles) = dense_float_source(shape, LONG_TILE_BYTES).unwrap();
        assert_eq!(tiles, 33);
        assert!(dense_float_source(shape, LONG_TILE_BYTES - 1).is_none());
        assert!(dense_float_source([4, 2, 751, 255, width], LONG_TILE_BYTES).is_none());
        assert!(dense_float_source([4, 2, 255, 751, width], LONG_TILE_BYTES).is_none());
    }

    #[test]
    fn shared_float_tiles_cover_partial_groups_and_keep_direct_stores_aligned() {
        for tail in 0..32 {
            assert!(dense_float_tiles(
                [4, 2, 256 + tail, 257, 64],
                LONG_TILE_BYTES
            ));
            assert_eq!(
                dense_float_tiles([4, 2, 1024 + tail, 1024, 512], LONG_TILE_BYTES),
                tail == 0
            );
        }
        for (q, k) in [(255, 1024), (1024, 255)] {
            assert!(!dense_float_tiles([4, 2, q, k, 128], LONG_TILE_BYTES));
        }
        assert!(!dense_float_tiles(
            [4, 2, 257, 257, 64],
            LONG_TILE_BYTES - 1
        ));
    }

    #[test]
    fn short_key_tiles_require_long_queries_and_a_complete_key_window() {
        for keys in [128, 130, 255] {
            assert!(dense_float_tiles([48, 24, 1024, keys, 64], LONG_TILE_BYTES));
            assert!(!dense_float_tiles(
                [48, 24, 1023, keys, 64],
                LONG_TILE_BYTES
            ));
            assert!(!dense_float_tiles(
                [48, 24, 1025, keys, 72],
                LONG_TILE_BYTES
            ));
        }
        for shape in [[48, 24, 1025, 127, 64], [48, 25, 1025, 130, 64]] {
            assert!(!dense_float_tiles(shape, LONG_TILE_BYTES));
        }
        assert!(!dense_float_tiles(
            [48, 24, 1025, 130, 64],
            LONG_TILE_BYTES - 1
        ));
    }

    #[test]
    fn float_tiles_require_complete_rows_and_bounded_offsets() {
        let shape = [4, 2, 1024, 1025, 512];
        for width in 56..=136 {
            let mut candidate = shape;
            candidate[4] = width;
            assert_eq!(
                dense_float_source(candidate, LONG_TILE_BYTES).is_some(),
                (64..=128).contains(&width) && width % 8 == 0,
                "width={width}"
            );
        }
        assert!(dense_float_source(shape, LONG_TILE_BYTES).is_some());
        assert!(dense_float_source(shape, LONG_TILE_BYTES - 1).is_none());
        for (axis, value) in [
            (0, 3),
            (1, 0),
            (2, 992),
            (2, 1026),
            (3, 1023),
            (3, i32::MAX),
            (4, 256),
        ] {
            let mut invalid = shape;
            invalid[axis] = value;
            assert!(dense_float_source(invalid, LONG_TILE_BYTES).is_none());
        }
    }

    #[test]
    fn wide_prefill_needs_long_rows_and_sufficient_parallelism() {
        let shape = [1, 16, 2, 256, 256, 0, 512, 512, 1, 0, 0, 0, 0, 0, 0, 0];
        assert!(wide_prefill(shape));
        for (axis, value) in [(1, 8), (3, 1), (4, 255), (6, 256), (7, 513), (13, 64)] {
            let mut other = shape;
            other[axis] = value;
            assert!(!wide_prefill(other));
        }
    }

    #[test]
    #[ignore = "requires the Metal backend"]
    fn metal_wide_prefill_matches_two_value_stripes() -> anyhow::Result<()> {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            for seq in [false, true] {
                let make = |batch| {
                    let mut g = graph(dtype, [batch, 8, 2, 257, 257, 512, 512], false, seq);
                    g.node_mut(NodeId(0))
                        .attributes_mut()
                        .insert("is_causal".into(), Attribute::Int(1));
                    g
                };
                let data = [8, 2, 2].map(|heads| {
                    (0..heads * 257 * 512)
                        .map(|i| 0x3b00u16 + ((i * 17) % 1021) as u16)
                        .collect::<Vec<_>>()
                });
                let run = |batch, inputs: &[Vec<u16>; 3]| {
                    run_typed_metal(
                        &make(batch),
                        &inputs.each_ref().map(Vec::as_slice),
                        dtype,
                        0xdead,
                    )
                };
                let single = run(1, &data)?;
                let paired = run(2, &data.map(|x| x.repeat(2)))?;
                assert_eq!(paired.len(), single.len() * 2);
                assert!(paired.iter().eq(single.iter().cycle().take(paired.len())));
            }
        }
        Ok(())
    }

    #[test]
    fn dense_tiles_require_one_full_query_and_key_window() {
        let mut geom = [2, 4, 2, 64, 128, 0, 40, 40, 0, 0, 0, 0, 0, 0, 0, 0];
        for layout in [0, 4] {
            geom[8] = layout;
            for queries in 8..=16 {
                geom[3] = queries;
                assert!(can_tile(geom));
            }
            for keys in [8, 9, 15, 16, 17, 24, 31, 32, 33, 77, 127, 128, 129] {
                geom[4] = keys;
                assert!(can_tile(geom));
            }
            for (index, value) in [
                (3, 7),
                (4, 7),
                (5, 1),
                (7, 48),
                (8, layout | 1),
                (8, layout | 2),
                (8, layout | 8),
                (10, 1f32.to_bits() as i32),
                (13, 32),
            ] {
                let mut other = geom;
                other[index] = value;
                assert!(!can_tile(other), "{other:?}");
            }
        }
    }

    #[test]
    fn short_banks_require_enough_work_per_query_tile() {
        for (q, k, d, expected) in [
            (8, 8, 64, true),
            (9, 9, 80, false),
            (32, 8, 80, false),
            (9, 16, 80, false),
            (12, 12, 80, true),
            (17, 17, 80, true),
            (17, 17, 128, false),
            (32, 32, 128, true),
        ] {
            assert_eq!(
                can_tile([1, 4, 2, q, k, 0, d, d, 4, 0, 0, 0, 0, 0, 0, 0]),
                expected
            );
        }
    }

    #[test]
    fn wide_attention_tiling_requires_aligned_equal_heads() {
        let mut shape = [1, 8, 2, 256, 77, 0, 160, 160, 4, 0, 0, 0, 0, 0, 0, 0];
        assert!(can_tile(shape));
        assert_eq!(tile_threads(128, false), Some(32));
        assert_eq!(tile_threads(160, false), None);
        assert_eq!(tile_threads(160, true), Some(128));
        assert!(cooperative_pv(shape, 20608));
        assert!(!cooperative_pv(shape, 20607));
        for (queries, expected) in [
            (31, false),
            (32, false),
            (33, false),
            (96, false),
            (127, false),
            (128, true),
            (129, true),
        ] {
            shape[3] = queries;
            assert_eq!(cooperative_pv(shape, 20608), expected);
        }
        for (d, v, tiled) in [
            (160, 128, false),
            (161, 161, false),
            (192, 192, true),
            (200, 200, false),
        ] {
            shape[6] = d;
            shape[7] = v;
            assert_eq!(can_tile(shape), tiled);
        }
    }

    #[test]
    fn cooperative_attention_can_amortize_either_sequence_axis() {
        for (queries, keys, expected) in [
            (224, 511, false),
            (255, 77, false),
            (255, 512, true),
            (256, 31, false),
            (256, 32, true),
            (257, 77, true),
            (512, 256, true),
        ] {
            let shape = [1, 1, 1, queries, keys, 0, 64, 64, 0, 0, 0, 0, 0, 0, 0, 0];
            assert_eq!(
                can_tile(shape) && cooperative_pv(shape, 12416),
                expected,
                "{shape:?}"
            );
            assert!(!cooperative_pv(shape, 12415));
        }
    }

    #[test]
    fn cooperative_attention_respects_tiles_and_scratch() {
        let geom = [1, 4, 2, 32, 512, 0, 64, 64, 4, 0, 0, 0, 0, 0, 0, 0];
        for (index, value) in [(3, 24), (3, 120), (4, 511), (6, 32), (6, 44), (6, 200)] {
            let mut other = geom;
            other[index] = value;
            assert!(!cooperative_pv(other, 32768));
        }
        for (queries, keys, tiles) in [
            (32, 513, 1),
            (256, 32, 8),
            (257, 33, 9),
            (1024, 77, 32),
            (128, 543, 4),
            (129, 513, 5),
            (136, 513, 5),
            (144, 527, 5),
            (152, 544, 5),
            (159, 544, 5),
        ] {
            let mut shape = geom;
            shape[3] = queries;
            shape[4] = keys;
            assert!(can_tile(shape) && cooperative_pv(shape, 12416));
            assert_eq!(tiled_source(shape, 0.125, "half", true, 12416).1, tiles);
            assert_eq!(
                tiled_source(shape, 0.125, "half", false, 12416).1,
                (queries as u32).div_ceil(8)
            );
        }
        for width in (40..=MAX_TILED_WIDTH).step_by(8) {
            let shared = width >= 96;
            let bytes = 128 + 128 * width as u32 + if shared { 0 } else { 4096 };
            let mut shape = geom;
            shape[6] = width;
            shape[7] = width;
            assert!(can_tile(shape) && cooperative_pv(shape, bytes));
            assert!(!cooperative_pv(shape, bytes - 1));
            let (source, _) = tiled_source(shape, 0.125, "half", true, bytes);
            let columns = if shared { width } else { 32 };
            assert!(source.contains(&format!("threadgroup float slab[32*{columns}]")));
            assert_eq!(source.contains("threadgroup float* rows = slab;"), shared);
            assert_eq!(source.contains("threadgroup float rows["), !shared);
        }
        for wide in [false, true] {
            let (source, _) = tiled_source(geom, 0.125, "half", wide, 12416);
            assert_eq!(source.contains("pv.run("), wide);
            assert_eq!(source.contains("bank.slice(column, start)"), wide);
            assert!(!source.contains("threadgroup float values["));
            assert!(source.contains("simdgroup_multiply_accumulate(dot,"));
        }
    }

    #[test]
    fn shared_dot_respects_memory_and_head_strides() {
        for (keys, bytes, shared) in [
            (511, 32768, false),
            (512, 16511, false),
            (512, 16512, true),
            (513, 32768, true),
        ] {
            for width in [40, 64, 80, 128, 160, 192] {
                let shape = [2, 4, 2, 129, keys, 0, width, width, 4, 0, 0, 0, 0, 0, 0, 0];
                if !cooperative_pv(shape, bytes) {
                    continue;
                }
                let (source, tiles) = tiled_source(shape, 0.125, "half", true, bytes);
                assert_eq!(tiles, 5);
                assert_eq!(source.contains("qk.run("), shared);
                if width <= 128 {
                    let small = tiled_source(shape, 0.125, "half", false, bytes).0;
                    assert_eq!(small.contains("offset+=128"), shared);
                    assert_eq!(small.contains("qk.run("), shared);
                }
                if shared {
                    assert!(source.contains(&format!("slab[32*{}]", 128.max(width))));
                    assert!(source.contains("threadgroup float* rows = slab;"));
                    assert_eq!(source.contains("dynamic_length_v"), width % 16 != 0);
                    assert!(source.contains(&format!("array<int,2>{{1,2*{width}}}")));
                }
            }
        }
    }

    #[test]
    fn split_keys_bound_work_and_scratch() {
        assert_eq!(key_splits(16, 4096, 256), 128);
        assert_eq!(key_splits(16, 255, 256), 1);
        assert_eq!(key_splits(16, 4096, 257), 64);
        assert_eq!(key_splits(16, 4096, 512), 64);
        assert_eq!(key_splits(16, 4096, 513), 1);
        assert_eq!(key_splits(512, 4096, 512), 2);
        assert_eq!(key_splits(513, 4096, 512), 1);
        assert_eq!(key_splits(2048, 4096, 256), 1);
        for rows in [1, 7, 128, 512, 1025, 2048] {
            for keys in [256, 257, 513, 4096, 24576] {
                for width in [128, 256, 257, 512, 513] {
                    let splits = key_splits(rows, keys, width);
                    assert!(keys / splits >= 32);
                    assert!(splits == 1 || rows * splits * (width + 2) <= 2048 * 258);
                }
            }
        }
    }

    #[test]
    fn packed_attention_checks_types_and_geometry() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let g = graph(dtype, [1, 8, 2, 8, 33, 256, 256], false, false);
            assert!(admits_source(&g));
            let node = g.node(NodeId(0));
            assert!(standalone_graph_op(&g, node));
            let spec = AttentionSpec::parse(node, 29).unwrap();
            let mut shapes = vec![vec![1, 8, 8, 256], vec![1, 2, 33, 256], vec![1, 2, 33, 128]];
            assert_eq!(spec.packed_geometry(&shapes).unwrap().1, [1, 8, 8, 128]);
            shapes[0][1] = 7;
            assert!(spec.packed_geometry(&shapes).is_none());
            let mut bad = g.clone();
            bad.value_mut(g.inputs()[1]).set_dtype(DataType::Float32);
            assert!(!standalone_graph_op(&bad, bad.node(NodeId(0))));
        }
    }

    #[test]
    fn packed_attention_sequence_first_requires_grouped_heads_and_consistent_widths() {
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let g = graph(dtype, [2, 4, 2, 5, 7, 3, 9], false, true);
            let node = g.node(NodeId(0));
            assert!(admits_source(&g));
            assert!(standalone_graph_op(&g, node));
            let spec = AttentionSpec::parse(node, 29).unwrap();
            let mut shapes = vec![vec![2, 5, 12], vec![2, 7, 6], vec![2, 7, 18]];
            assert_eq!(spec.packed_geometry(&shapes).unwrap().1, [2, 5, 36]);
            shapes[1][2] = 7;
            assert!(spec.packed_geometry(&shapes).is_none());
            let mut bad = node.clone();
            bad.attributes.remove("kv_num_heads");
            assert!(!admits(&g, &bad));
            for kv in [0, 3] {
                bad.attributes
                    .insert("kv_num_heads".into(), Attribute::Int(kv));
                assert!(!admits(&g, &bad));
            }
        }
    }

    #[test]
    #[ignore = "requires the Metal backend"]
    fn metal_direct_half_attention() -> anyhow::Result<()> {
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| anyhow::anyhow!("select a Metal backend"))?;
        let backend = crate::Backend::load(std::path::Path::new(&path))?;
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let fp16 = dtype == DataType::Float16;
            let encode = |x| {
                if fp16 {
                    half::f16::from_f32(x).to_bits()
                } else {
                    half::bf16::from_f32(x).to_bits()
                }
            };
            let decode = |x| {
                if fp16 {
                    half::f16::from_bits(x).to_f32()
                } else {
                    half::bf16::from_bits(x).to_f32()
                }
            };
            for (dims, causal, right, sequence_first) in [
                // Four SIMD groups, grouped KV and separate batches. Also
                // exercise more than one workgroup along the query axis.
                ([2, 4, 2, 32, 512, 64, 64], false),
                ([2, 4, 2, 32, 512, 128, 128], false),
                ([2, 4, 2, 32, 513, 40, 40], false),
                ([1, 2, 1, 129, 639, 80, 80], false),
                ([1, 1, 1, 32, 2560, 40, 40], false),
                ([1, 1, 1, 32, 4096, 64, 64], false),
                // Wide heads with overlapping tails and the short-query fallback.
                ([1, 2, 1, 17, 77, 160, 160], false),
                ([1, 2, 1, 257, 77, 160, 160], false),
                ([1, 1, 1, 32, 513, 192, 192], false),
                ([1, 2, 2, 160, 77, 160, 160], false),
                ([2, 2, 1, 129, 33, 136, 136], false),
                ([1, 1, 1, 64, 544, 64, 64], false),
                // One to three spare groups. Exercise overlapping key windows
                // and head boundaries in both packed layouts.
                ([1, 1, 1, 129, 513, 64, 64], false),
                ([1, 1, 1, 136, 513, 128, 128], false),
                ([2, 2, 1, 159, 513, 48, 48], false),
                ([2, 4, 2, 13, 77, 40, 40], false),
                // One key window, overlapping tails on both axes, and
                // grouped cross-attention with different batch contents.
                ([1, 1, 1, 256, 32, 128, 128], false),
                ([1, 1, 1, 257, 33, 40, 40], false),
                ([2, 4, 2, 259, 77, 64, 64], false),
                // Minimum shared slab, several reuses and a partial
                // final workgroup with three overlapping SIMD groups.
                ([2, 2, 1, 257, 129, 96, 96], false),
                ([2, 2, 1, 144, 527, 40, 40], false),
                ([1, 1, 1, 152, 543, 64, 64], false),
                // Short banks, grouped heads, query tails, and up to seven
                // duplicate keys in the last fragment.
                ([2, 4, 2, 8, 8, 40, 40], false),
                ([2, 4, 2, 13, 9, 64, 64], false),
                ([1, 2, 1, 16, 16, 80, 80], false),
                ([1, 2, 1, 17, 17, 80, 80], false),
                ([1, 2, 1, 24, 24, 16, 16], false),
                ([1, 2, 1, 256, 31, 40, 40], false),
                // The last block overlaps 31 and 19 keys respectively.
                ([1, 2, 1, 8, 33, 8, 8], false),
                // Exercise both sides of vector boundaries and multiple query tiles.
                ([1, 2, 1, 24, 35, 16, 16], false),
                ([1, 2, 1, 16, 36, 24, 24], false),
                ([1, 2, 1, 16, 37, 64, 64], false),
                ([1, 2, 2, 8, 63, 80, 80], false),
                ([2, 4, 2, 16, 77, 40, 40], false),
                ([2, 4, 2, 16, 128, 40, 40], false),
                ([1, 2, 2, 8, 160, 128, 128], false),
                ([1, 8, 2, 8, 33, 256, 256], false),
                // 33 keys per split, with a short final split and value stripe.
                ([1, 4, 2, 3, 259, 128, 129], false),
                ([1, 4, 2, 3, 513, 16, 65], false),
                ([1, 8, 2, 2, 4096, 256, 256], false),
                ([1, 8, 2, 1, 513, 512, 512], false),
                ([1, 2, 1, 1, 259, 512, 257], false),
                ([1, 1, 1, 1, 257, 7, 3], false),
                ([2, 4, 2, 5, 5, 7, 9], true),
                ([1, 3, 1, 3, 7, 5, 3], false),
                ([1, 1, 1, 1, 3, 8, 259], false),
            ]
            .into_iter()
            .chain((9..16).map(|s| ([1, 1, 1, s, 33, 16, 16], false)))
            .chain(
                (40..=MAX_TILED_WIDTH as usize)
                    .step_by(8)
                    .map(|width| ([1, 1, 1, 32, 512, width, width], false)),
            )
            .map(|(dims, causal)| (dims, causal, None))
            .chain([([1, 4, 2, 7, 11, 8, 5], false, Some(2usize))])
            .flat_map(|(dims, causal, right)| [false, true].map(|seq| (dims, causal, right, seq)))
            {
                let [b, h, kv, s, t, d, v] = dims;
                let mut g = graph(dtype, dims, causal, sequence_first);
                if let Some(distance) = right {
                    g.node_mut(NodeId(0))
                        .attributes_mut()
                        .insert("right_window_size".into(), Attribute::Int(distance as i64));
                }
                let kernel =
                    prepare_graph_op(backend.primitive_api.clone(), &g, g.node(NodeId(0)))?;
                let layouts = g
                    .inputs()
                    .iter()
                    .chain(g.outputs())
                    .map(|&id| {
                        let shape = logical_shape(&g, id).unwrap();
                        let strides = compute_contiguous_strides(&shape).unwrap();
                        (shape, strides)
                    })
                    .collect::<Vec<_>>();
                let data = layouts[..3]
                    .iter()
                    .enumerate()
                    .map(|(port, (shape, _))| {
                        (0..shape.iter().product::<usize>())
                            .map(|i| {
                                if t >= 2048 && s == 32 {
                                    // Exercise non-exact FP32 dot sums on long spatial banks.
                                    encode((((i * 397 + port * 193) % 1009) as f32 - 504.) / 377.)
                                } else {
                                    encode((((i * 17 + port * 3) % 43) as f32 - 21.) / 16.)
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let feeds = layouts
                    .iter()
                    .zip(&data)
                    .map(|((shape, strides), buf)| {
                        TensorView::new(
                            DevicePtr(buf.as_ptr().cast()),
                            dtype,
                            shape,
                            strides,
                            DeviceId::cpu(),
                        )
                    })
                    .collect::<Vec<_>>();
                let mut out = vec![0xdead_u16; b * h * s * v + 1];
                kernel.execute(
                    &feeds,
                    &mut [TensorMut::new(
                        DevicePtrMut(out.as_mut_ptr().cast()),
                        dtype,
                        &layouts[3].0,
                        &layouts[3].1,
                        DeviceId::cpu(),
                    )],
                )?;
                assert_eq!(out.pop(), Some(0xdead));
                if b == 1 && h == 1 && s >= 8 && t >= 32 && d == v && !causal && right.is_none() {
                    if d > 128 && s == 32 && t >= 512 {
                        // Eight queries would use the row kernel with a different
                        // reduction order. Check the same rows in two workgroups.
                        let twice = graph(dtype, [b, h, kv, 2 * s, t, d, v], false, sequence_first);
                        let repeated = data[0].repeat(2);
                        let reference = run_typed_metal(
                            &twice,
                            &[&repeated, &data[1], &data[2]],
                            dtype,
                            0xdead,
                        )?;
                        assert_eq!(reference, out.repeat(2));
                    } else {
                        // Eight queries force the original single-SIMD path. The
                        // same rows must round identically across all wide tiles.
                        let small = graph(dtype, [b, h, kv, 8, t, d, v], false, sequence_first);
                        for start in (0..s).step_by(8) {
                            let first = start.min(s - 8);
                            let q = &data[0][first * d..(first + 8) * d];
                            let y = &out[first * v..(first + 8) * v];
                            let reference =
                                run_typed_metal(&small, &[q, &data[1], &data[2]], dtype, 0xdead)?;
                            assert_eq!(y, reference);
                        }
                    }
                }
                for row in 0..b * h * s {
                    let batch = row / (h * s);
                    let (head, pos) = if sequence_first {
                        (row % h, row / h % s)
                    } else {
                        (row / s % h, row % s)
                    };
                    let kv_row = |i| {
                        let group = head / (h / kv);
                        if sequence_first {
                            (batch * t + i) * kv + group
                        } else {
                            (batch * kv + group) * t + i
                        }
                    };
                    let range = if causal {
                        pos.saturating_sub(1)..pos + 1
                    } else if let Some(distance) = right {
                        0..(pos + distance + 1).min(t)
                    } else {
                        0..t
                    };
                    let scores = range
                        .clone()
                        .map(|i| {
                            let x = (0..d)
                                .map(|j| {
                                    decode(data[0][row * d + j])
                                        * decode(data[1][kv_row(i) * d + j])
                                })
                                .sum::<f32>()
                                / (d as f32).sqrt();
                            if causal { 2. * (x / 2.).tanh() } else { x }
                        })
                        .collect::<Vec<_>>();
                    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let probs = scores.iter().map(|s| (s - peak).exp()).collect::<Vec<_>>();
                    let denom = probs.iter().sum::<f32>();
                    for col in 0..v {
                        let want = range
                            .clone()
                            .zip(&probs)
                            .map(|(i, p)| p * decode(data[2][kv_row(i) * v + col]))
                            .sum::<f32>()
                            / denom;
                        let actual = decode(out[row * v + col]);
                        assert!(
                            (want - actual).abs() < if fp16 { 0.001 } else { 0.006 },
                            "{dtype:?} {dims:?} at {row},{col} expected {want}, got {actual}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
