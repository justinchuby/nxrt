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

    fn compile(&self, backend: Arc<Backend>, dtype: DataType) -> Result<DeviceGraph> {
        let [axis, minimum, last, _] = self.parameters;
        let axis = axis as usize;
        let count = self.input.iter().product::<i32>();
        let length = self.input[axis];
        let inner = self.input[axis + 1..].iter().product::<i32>();
        let words = (count / length)
            .checked_mul(2)
            .filter(|n| *n <= i32::MAX - 3)
            .ok_or_else(|| {
                EpError::KernelFailed("ML Drift index output exceeds signed word capacity".into())
            })?;
        let grid = region::builder::word_grid(words as usize);
        let mut builder = region::builder::Builder::new(&backend.builder_api)?;
        let (input, read) = match dtype {
            DataType::Float32 => (
                builder.float_input([1, 1, 1, count])?,
                r#"
      float candidate = args.src.Read(0, 0, src / 4)[src % 4];
      bool better = args.minimum != 0 ? candidate < best : candidate > best;
      bool equal = candidate == best;
"#,
            ),
            DataType::Int64 => {
                let lanes = count
                    .checked_mul(2)
                    .filter(|n| *n <= i32::MAX - 3)
                    .ok_or_else(|| {
                        EpError::KernelFailed(
                            "ML Drift INT64 reduction exceeds signed word capacity".into(),
                        )
                    })?;
                (
                    builder.word_input([1, 1, 1, lanes])?,
                    r#"
      int4 pair = args.src.Read(0, 0, src / 2);
      int2 candidate = (src % 2 == 0) ? pair.xy : pair.zw;
      uint low = ucl::Reinterpret<int, uint>(candidate.x);
      uint previous = ucl::Reinterpret<int, uint>(best.x);
      bool equal = candidate.y == best.y && low == previous;
      bool less = candidate.y < best.y || (candidate.y == best.y && low < previous);
      bool better = args.minimum != 0 ? less : (!less && !equal);
"#,
                )
            }
            _ => {
                return Err(EpError::KernelFailed(
                    "ML Drift index reduction needs FP32 or INT64".into(),
                ));
            }
        };
        let source = REDUCE_INDICES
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
            .replace("args.last", &last.to_string());
        let output =
            builder.named_word_shader([(c"src", input)], [1, 1, 1, words], Some(grid), &source)?;
        let handle = builder.finish(&[output])?;
        Ok(DeviceGraph { handle, backend })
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
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + y) * args.grid_x + x;
  if (slice >= args.output.Slices()) return;
  int4 result = args.output::zero_value;
  for (int lane = 0; lane < 2; ++lane) {
    int index = slice * 2 + lane;
    if (index >= args.output.Channels() / 2) break;
    int base = (index / args.inner) * args.length * args.inner + index % args.inner;
    BEST_VALUE
    for (int i = 0; i < args.length; ++i) {
      int src = base + i * args.inner;
      READ_VALUE
      if (i == 0 || better || (args.last != 0 && equal)) {
        best = candidate;
        result[lane * 2] = i;
      }
    }
  }
  args.output.Write(result, 0, 0, slice);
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
