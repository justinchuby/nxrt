use super::*;

pub(super) struct ArgReduction {
    input: [i32; 4],
    parameters: [i32; 4],
    output_shape: Vec<usize>,
}

impl ArgReduction {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        let minimum = match node.op_type.as_str() {
            "ArgMax" => false,
            "ArgMin" => true,
            _ => return None,
        };
        let [shape] = shapes else { return None };
        if !node.is_default_domain()
            || opset == 0
            || node.inputs().len() != 1
            || node.inputs()[0].is_none()
            || node.outputs().len() != 1
            || node.outputs()[0].is_none()
        {
            return None;
        }
        let mut axis = 0;
        let mut keepdims = true;
        let mut last = false;
        for (name, value) in &node.attributes {
            let value = value.as_int()?;
            match (name.as_str(), value) {
                ("axis", axis_value) => axis = axis_value,
                ("keepdims", 0 | 1) => keepdims = value != 0,
                ("select_last_index", 0 | 1) if opset >= 12 => last = value != 0,
                _ => return None,
            }
        }
        let axis = nxrt_ir::squeeze::normalize_axes(&[axis], shape.len()).ok()?[0];
        let input = bhwc(shape)?;
        let mut output_shape = shape.clone();
        if keepdims {
            output_shape[axis] = 1;
        } else {
            output_shape.remove(axis);
        }
        Some(Self {
            input,
            parameters: [
                (4 - shape.len() + axis) as i32,
                minimum.into(),
                last.into(),
                0,
            ],
            output_shape,
        })
    }

    pub(crate) fn first_row_max(&self, expected: &[usize]) -> bool {
        self.parameters == [3, 0, 0, 0] && self.output_shape == expected
    }

    fn reduce_dense<T: Copy + PartialOrd>(
        &self,
        src: &[T],
        dst: &mut [std::mem::MaybeUninit<i64>],
    ) {
        let [axis, minimum, last, _] = self.parameters;
        let axis = axis as usize;
        let length = self.input[axis] as usize;
        let inner = self.input[axis + 1..].iter().product::<i32>() as usize;
        for (block, indices) in src
            .chunks_exact(length * inner)
            .zip(dst.chunks_exact_mut(inner))
        {
            for (j, index) in indices.iter_mut().enumerate() {
                let mut best = block[j];
                let mut winner = 0;
                for i in 1..length {
                    let value = block[i * inner + j];
                    let better = if minimum != 0 {
                        value < best
                    } else {
                        value > best
                    };
                    if better || (last != 0 && value == best) {
                        best = value;
                        winner = i;
                    }
                }
                index.write(winner as i64);
            }
        }
    }

    fn compile(&self, backend: Arc<Backend>, dtype: DataType) -> Result<DeviceGraph> {
        let count = self.input.iter().product::<i32>();
        let words = self.output_words()?;
        let grid = region::builder::word_grid(words as usize);
        let mut builder = region::builder::Builder::new(&backend.builder_api)?;
        let input = match dtype {
            DataType::Float32 => builder.float_input([1, 1, 1, count])?,
            DataType::Int64 => builder.word_input([
                1,
                1,
                1,
                count
                    .checked_mul(2)
                    .filter(|n| *n <= i32::MAX - 3)
                    .ok_or_else(|| {
                        EpError::KernelFailed(
                            "ML Drift INT64 reduction exceeds signed word capacity".into(),
                        )
                    })?,
            ])?,
            _ => {
                return Err(EpError::KernelFailed(
                    "ML Drift index reduction needs FP32 or INT64".into(),
                ));
            }
        };
        let source = self.source(dtype, [1, 1, 1, count], [1, 1, 1, words], grid);
        let output =
            builder.named_word_shader([(c"src", input)], [1, 1, 1, words], Some(grid), &source)?;
        let handle = builder.finish(&[output])?;
        Ok(DeviceGraph { handle, backend })
    }

    fn output_words(&self) -> Result<i32> {
        self.output_shape
            .iter()
            .product::<usize>()
            .checked_mul(2)
            .filter(|&n| n <= (i32::MAX - 3) as usize)
            .map(|n| n as i32)
            .ok_or_else(|| {
                EpError::KernelFailed("ML Drift index output exceeds signed word capacity".into())
            })
    }

    pub(crate) fn emit_graph(
        &self,
        builder: &mut crate::drift::builder::Builder,
        input: &crate::drift::builder::Value,
        dtype: DataType,
        expected: &[usize],
        subgroup: bool,
    ) -> Result<crate::drift::builder::Value> {
        use crate::drift::builder::{Scalar, Tensor};
        let fail = || {
            EpError::KernelFailed(format!(
                "ML Drift index reduction requires matching FP32 or INT64 geometry, got {:?} for {:?} -> {expected:?}",
                input.shape(),
                self.input
            ))
        };
        let mut wire = self.input;
        if dtype == DataType::Int64 {
            wire[3] = wire[3].checked_mul(2).ok_or_else(fail)?;
        }
        if !matches!(dtype, DataType::Float32 | DataType::Int64)
            || input.shape() != wire
            || expected != self.output_shape
            || checked_dims(&wire.map(|d| d as usize)).is_none()
        {
            return Err(fail());
        }
        let words = self.output_words()?;
        let mut out = bhwc(expected).ok_or_else(fail)?;
        out[3] *= 2;
        let output = Tensor::new(out, Scalar::I32)?;
        if subgroup
            && dtype == DataType::Float32
            && self.parameters[0] == 3
            && let [1, 1, rows, channels] = self.input
            && out == [1, 1, rows, 2]
            && channels >= 4096
            && rows <= 256
            && builder.supports_x_workgroup(32)?
        {
            return parallel_indices(
                builder,
                input,
                output,
                rows,
                channels,
                self.parameters,
                None,
            )
            .map(|mut outputs| outputs.remove(0));
        }
        let grid = region::builder::word_grid(
            (out[3] as usize).div_ceil(4) * 4 * (words / out[3]) as usize,
        );
        let source = self.source(dtype, self.input, out, grid);
        // SAFETY: each thread owns one padded output slice. Only logical lanes
        // enter the reduction, whose axis and products are checked above.
        let result = unsafe {
            builder.shader(
                &source,
                &[(c"src", input)],
                &[(c"output", output)],
                Some(grid.map(|x| x as u32)),
                None,
            )
        }?;
        Ok(result[0].clone())
    }

    fn source(&self, dtype: DataType, input: [i32; 4], output: [i32; 4], grid: [i32; 3]) -> String {
        let [axis, minimum, last, _] = self.parameters;
        let axis = axis as usize;
        let length = self.input[axis];
        let inner = self.input[axis + 1..].iter().product::<i32>();
        let read = if dtype == DataType::Float32 {
            r#"
      float candidate = args.src.Read(ix, iy, channel / 4, ib)[channel % 4];
      bool better = args.minimum != 0 ? candidate < best : candidate > best;
      bool equal = candidate == best;
"#
        } else {
            r#"
      int4 pair = args.src.Read(ix, iy, channel / 2, ib);
      int2 candidate = (channel % 2 == 0) ? pair.xy : pair.zw;
      uint low = ucl::Reinterpret<int, uint>(candidate.x);
      uint previous = ucl::Reinterpret<int, uint>(best.x);
      bool equal = candidate.y == best.y && low == previous;
      bool less = candidate.y < best.y || (candidate.y == best.y && low < previous);
      bool better = args.minimum != 0 ? less : (!less && !equal);
"#
        };
        REDUCE_INDICES
            .replace("INPUT_C", &input[3].to_string())
            .replace("INPUT_W", &input[2].to_string())
            .replace("INPUT_H", &input[1].to_string())
            .replace(
                "OUTPUT_ROWS",
                &output[..3].iter().product::<i32>().to_string(),
            )
            .replace("READ_VALUE", read)
            .replace(
                "BEST_VALUE",
                if dtype == DataType::Float32 {
                    "float best = 0.0f;"
                } else {
                    "int2 best = ucl::Init<int2>(0);"
                },
            )
            .replace("args.grid_x", &grid[0].to_string())
            .replace("args.grid_y", &grid[1].to_string())
            .replace("args.inner", &inner.to_string())
            .replace("args.length", &length.to_string())
            .replace("args.minimum", &minimum.to_string())
            .replace("args.last", &last.to_string())
    }
}

pub(super) fn supports(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let ([shape], [dt]) = (shapes, dtypes) else {
        return false;
    };
    if !cfg!(target_endian = "little") || !matches!(dt, DataType::Float32 | DataType::Int64) {
        return false;
    }
    let dims = shape
        .iter()
        .map(|d| d.as_static().unwrap_or(1))
        .collect::<Vec<_>>();
    ArgReduction::parse(node, opset, &[dims]).is_some_and(|spec| {
        let limit = (i32::MAX - 3) as usize / 2;
        (*dt != DataType::Int64 || spec.input.iter().product::<i32>() as usize <= limit)
            && spec.output_shape.iter().product::<usize>() <= limit
    })
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Box<dyn Kernel> {
    let node = node.clone();
    runtime_geometry::prepare("index reduction", move |shapes| {
        let spec=ArgReduction::parse(&node,opset,shapes).ok_or_else(||EpError::KernelFailed(format!("ML Drift {} needs a nonempty reduction axis and rank 1–4 input within GPU limits, got {shapes:?}",node.op_type)))?;
        Ok(Box::new(ArgKernel {
            backend: backend.clone(),
            spec,
            input_shape: shapes[0].clone(),
            graph: Mutex::new(None),
        }))
    })
}

struct ArgKernel {
    backend: Arc<Backend>,
    spec: ArgReduction,
    graph: Mutex<Option<(DataType, DeviceGraph)>>,
    input_shape: Vec<usize>,
}

impl Kernel for ArgKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift ArgMax and ArgMin require one input and one output".into(),
            ));
        };
        let source = input.data_ptr::<i32>();
        let destination = output.data_ptr_mut::<i64>();
        if !matches!(input.dtype, DataType::Float32 | DataType::Int64)
            || input.shape != self.input_shape
            || !input.is_contiguous()
            || !input.device.device_type.is_host_accessible()
            || output.dtype != DataType::Int64
            || output.shape != self.spec.output_shape
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || input.is_absent()
            || output.is_absent()
            || source.is_null()
            || !source.is_aligned()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift ArgMax or ArgMin requires dense host FP32 or INT64 input {:?} and INT64 output {:?}",
                self.input_shape, self.spec.output_shape,
            )));
        }
        input.validate()?;
        output.validate()?;
        validate_disjoint_buffers(
            "index reduction",
            source.cast(),
            input.byte_size(),
            destination.cast(),
            output.byte_size(),
        )?;
        // Bound the complete scan, not just the (often scalar) output.
        // Word-aligned INT64 buffers can still use the two-word shader.
        if input.byte_size() <= MAX_HOST_LAYOUT_BYTES
            && (input.dtype == DataType::Float32 || source.cast::<i64>().is_aligned())
        {
            // SAFETY: Dense, disjoint host spans and their alignment were
            // checked above. The destination need not be initialized.
            unsafe {
                let dst =
                    std::slice::from_raw_parts_mut(destination.cast(), output.byte_size() / 8);
                if input.dtype == DataType::Float32 {
                    self.spec.reduce_dense(
                        std::slice::from_raw_parts(source.cast::<f32>(), input.byte_size() / 4),
                        dst,
                    );
                } else {
                    self.spec.reduce_dense(
                        std::slice::from_raw_parts(source.cast::<i64>(), input.byte_size() / 8),
                        dst,
                    );
                }
            }
            return Ok(());
        }
        let mut cache = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift index reduction cache lock poisoned".into())
        })?;
        if cache.as_ref().is_none_or(|(dt, _)| *dt != input.dtype) {
            *cache = Some((
                input.dtype,
                self.spec.compile(self.backend.clone(), input.dtype)?,
            ));
        }
        let (_, graph) = cache.as_ref().expect("validated index reduction");
        let mut error = [0; 1024];
        // SAFETY: Dense disjoint slots cover all compiled words, including
        // both halves of each INT64 index. The run retains neither pointer.
        let status = unsafe {
            graph
                .handle
                .run(&[source.cast()], &[destination.cast()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute ArgMax or ArgMin", &error));
        }
        Ok(())
    }
}

// Emit two little-endian INT64 indices per vector directly into the caller's
// buffer. Compare signed high halves and unsigned low halves for INT64 data.
const REDUCE_INDICES: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.grid_x || y >= args.grid_y) return;
  int linear = (ucl::GetGlobalId<2>() * args.grid_y + y) * args.grid_x + x;
  int row = linear / args.output.Slices();
  if (row >= OUTPUT_ROWS) return;
  int slice = linear % args.output.Slices();
  int ox = row % args.output.Width();
  int oy = row / args.output.Width() % args.output.Height();
  int ob = row / args.output.Width() / args.output.Height();
  int4 result = args.output::zero_value;
  for (int lane = 0; lane < 2; ++lane) {
    int col = slice * 2 + lane;
    if (col >= args.output.Channels() / 2) break;
    int index = row * (args.output.Channels() / 2) + col;
    int base = (index / args.inner) * args.length * args.inner + index % args.inner;
    BEST_VALUE
    for (int i = 0; i < args.length; ++i) {
      int src = base + i * args.inner;
      int channel = src % INPUT_C;
      int ix = src / INPUT_C % INPUT_W;
      int iy = src / INPUT_C / INPUT_W % INPUT_H;
      int ib = src / INPUT_C / INPUT_W / INPUT_H;
      READ_VALUE
      if (i == 0 || better || (args.last != 0 && equal)) {
        best = candidate;
        result[lane * 2] = i;
      }
    }
  }
  args.output.Write(result, ox, oy, slice, ob);
}
"#;

const SELECT_AXIS_INDEX: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
  args.output::type indices;
  for (int lane = 0; lane < 4; ++lane) {
    int c = s * 4 + lane;
    indices[lane] = 0;
    if (c < args.output.Channels()) {
      float4 first = args.src.Read(x, y, s, b);
      float best = first[lane];
      for (int i = 1; i < args.length; ++i) {
        int src_b = args.axis == 0 ? i : b;
        int src_y = args.axis == 1 ? i : y;
        int src_x = args.axis == 2 ? i : x;
        int src_c = args.axis == 3 ? i : c;
        float4 packed_lanes = args.src.Read(src_x, src_y, src_c / 4, src_b);
        float candidate = packed_lanes[src_c % 4];
        bool better = args.minimum != 0 ? candidate < best : candidate > best;
        if (better || (args.last != 0 && candidate == best)) {
          best = candidate;
          indices[lane] = i;
        }
      }
    }
  }
  args.output.Write(indices, x, y, s, b);
}
"#;

pub(super) fn select_axis_index(
    builder: &mut region::builder::Builder<'_>,
    input: region::builder::Value,
    mut output: [i32; 4],
    axis: usize,
    minimum: bool,
    last: bool,
) -> Result<region::builder::Value> {
    let length = output[axis];
    output[axis] = 1;
    let source = SELECT_AXIS_INDEX
        .replace("args.length", &length.to_string())
        .replace("args.axis", &axis.to_string())
        .replace("args.minimum", &i32::from(minimum).to_string())
        .replace("args.last", &i32::from(last).to_string());
    builder.named_word_shader([(c"src", input)], output, None, &source)
}

#[test]
fn dense_arg_reduction_preserves_ties_and_first_nan() {
    use std::mem::MaybeUninit;
    let mut spec = ArgReduction {
        input: [1, 2, 3, 2],
        parameters: [2, 0, 0, 0],
        output_shape: vec![2, 2],
    };
    let mut dst = [MaybeUninit::new(-1); 4];
    let nan = f32::NAN;
    let data = [nan, 0., 2., -0., 3., -1., 1., 4., nan, 5., 2., 5.];
    // SAFETY: Every slot starts initialized and the reduction only writes i64.
    let read = |v: MaybeUninit<i64>| unsafe { v.assume_init() };
    spec.reduce_dense(&data, &mut dst);
    assert_eq!(dst.map(read), [0, 0, 2, 1]);
    spec.parameters[2] = 1;
    spec.reduce_dense(&data, &mut dst);
    assert_eq!(dst.map(read), [0, 1, 2, 2]);
    spec.parameters[1] = 1;
    let lo = i64::MIN;
    let hi = i64::MAX;
    spec.reduce_dense(&[hi, lo, hi - 1, lo, hi, 0, 0, 2, -1, 1, lo, 1], &mut dst);
    assert_eq!(dst.map(read), [1, 1, 2, 2]);
}

#[test]
fn dynamic_arg_reduction_bounds_word_counts_and_axis() {
    use nxrt_ir::{Dim, NodeId, ValueId, static_shape};
    let mut node = Node::new(
        NodeId(0),
        "ArgMax",
        vec![Some(ValueId(0))],
        vec![ValueId(1)],
    );
    node.attributes
        .insert("axis".into(), nxrt_ir::Attribute::Int(-1));
    let dynamic = vec![Dim::Symbolic(nxrt_ir::SymbolId(0)), Dim::Static(100)];
    for dtype in [DataType::Int64, DataType::Float32] {
        assert!(supports(
            &node,
            29,
            std::slice::from_ref(&dynamic),
            &[dtype]
        ));
        assert!(!supports(&node, 29, &[static_shape([3, 0])], &[dtype]));
        assert!(!supports(
            &node,
            29,
            &[static_shape([1 << 30, 1])],
            &[dtype]
        ));
    }
    assert!(!supports(&node, 29, &[dynamic], &[DataType::Bool]));
}

pub(crate) fn checked_row_max(
    builder: &mut crate::drift::builder::Builder,
    input: &crate::drift::builder::Value,
    flags: crate::drift::builder::Tensor,
    indices: crate::drift::builder::Tensor,
    combined: bool,
) -> Result<(
    Option<crate::drift::builder::Value>,
    crate::drift::builder::Value,
)> {
    let [1, 1, rows, channels] = input.shape() else {
        return Err(EpError::KernelFailed("invalid checked row layout".into()));
    };
    if flags.shape() != [1, 1, rows, 1] || indices.shape() != [1, 1, rows, 2] {
        return Err(EpError::KernelFailed("invalid checked row outputs".into()));
    }
    let spec = ArgReduction {
        input: input.shape(),
        parameters: [3, 0, 0, 0],
        output_shape: vec![rows as usize, 1],
    };
    if combined {
        let outputs = parallel_indices(
            builder,
            input,
            indices,
            rows,
            channels,
            spec.parameters,
            Some(flags),
        )?;
        Ok((Some(outputs[1].clone()), outputs[0].clone()))
    } else {
        let index =
            spec.emit_graph(builder, input, DataType::Float32, &spec.output_shape, false)?;
        Ok((None, index))
    }
}

// Each subgroup scans disjoint channel slices and writes one (key, index).
// The second dispatch reduces those pairs without rereading the source.
// Checked rows carry the non-finite flag in the spare third word.
fn parallel_indices(
    builder: &mut crate::drift::builder::Builder,
    input: &crate::drift::builder::Value,
    output: crate::drift::builder::Tensor,
    rows: i32,
    channels: i32,
    parameters: [i32; 4],
    flags: Option<crate::drift::builder::Tensor>,
) -> Result<Vec<crate::drift::builder::Value>> {
    let [_, minimum, last, _] = parameters;
    let (declare, observe, merge, fold, save, write) = if flags.is_some() {
        (
            "float bad = 0.0f;",
            "if (mag >= 0x7f800000u) bad = 1.0f;",
            "bad = max(bad, float(pair.z));",
            "bad = min(1.0f, ucl::SubGroupReduceAdd(bad));",
            "value.z = int(bad);",
            "args.flags.Write(ucl::Init<float4>(bad), row, 0, 0);",
        )
    } else {
        ("", "", "", "", "", "")
    };
    use crate::drift::builder::{Scalar, Tensor};
    let splits = (channels as u32).div_ceil(512).min(1024);
    let partial = Tensor::new([1, 1, rows, splits as i32 * 4], Scalar::I32)?;
    let tie = if last != 0 { ">" } else { "<" };
    let invert = if minimum != 0 { "key = ~key;" } else { "" };
    let mut reduce = String::new();
    for delta in [16, 8, 4, 2, 1] {
        reduce.push_str(&format!(
            r#"
  {{
    uint k = ucl::SubGroupShuffleDown(best, {delta}u);
    int i = ucl::SubGroupShuffleDown(index, {delta}u);
    if (lane + {delta} < 32 && (k > best || (k == best && i {tie} index))) {{
      best = k;
      index = i;
    }}
  }}
"#
        ));
    }
    // Signed zero ties. NaN wins only in slot zero, matching the serial
    // comparison initialized from the first value. Key zero is padding.
    let first = format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int split = ucl::GetGlobalId<0>() / 32;
  int row = ucl::GetGlobalId<1>();
  uint best = 0u;
  int index = 0;
  {declare}
  for (int s = split * 32 + lane; s < args.src.Slices(); s += {splits} * 32) {{
    float4 v = args.src.Read(row, 0, s);
    for (int j = 0; j < 4; ++j) {{
      int i = s * 4 + j;
      if (i >= {channels}) break;
      uint bits = ucl::Reinterpret<float, uint>(v[j]);
      uint mag = bits & 0x7fffffffu;
      {observe}
      if (mag == 0u) bits = 0u;
      uint key = (bits & 0x80000000u) != 0u ? ~bits : bits ^ 0x80000000u;
      {invert}
      if (mag > 0x7f800000u) key = i == 0 ? 0xffffffffu : 0u;
      if (key > best || (key == best && i {tie} index)) {{
        best = key;
        index = i;
      }}
    }}
  }}
  {reduce}
  {fold}
  if (lane == 0) {{
    int4 value = ucl::Init<int4>(0);
    value.x = ucl::Reinterpret<uint, int>(best);
    value.y = index;
    {save}
    args.part.Write(value, row, 0, split);
  }}
}}
"#
    );
    let second = format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int row = ucl::GetGlobalId<1>();
  uint best = 0u;
  int index = 0;
  {declare}
  for (int s = lane; s < {splits}; s += 32) {{
    int4 pair = args.part.Read(row, 0, s);
    {merge}
    uint key = ucl::Reinterpret<int, uint>(pair.x);
    if (key > best || (key == best && pair.y {tie} index)) {{
      best = key;
      index = pair.y;
    }}
  }}
  {reduce}
  {fold}
  if (lane == 0) {{
    int4 value = ucl::Init<int4>(0);
    value.x = index;
    {write}
    args.output.Write(value, row, 0, 0);
  }}
}}
"#
    );
    // SAFETY: one full subgroup owns each partial and each output. Both
    // grids exactly cover the checked row count. Padding lanes never win.
    unsafe {
        let tmp = builder.shader(
            &first,
            &[(c"src", input)],
            &[(c"part", partial)],
            Some([32 * splits, rows as u32, 1]),
            Some([32, 1, 1]),
        )?;
        let mut ports = vec![(c"output", output)];
        if let Some(flags) = flags {
            ports.push((c"flags", flags));
        }
        builder.shader(
            &second,
            &[(c"part", &tmp[0])],
            &ports,
            Some([32, rows as u32, 1]),
            Some([32, 1, 1]),
        )
    }
}
