//! Routed GPU projections over the original group weight bank.

use std::sync::{Arc, Mutex};

use nxrt_ep_api::{
    EpError, Kernel, Result, TensorMut, TensorView,
    packed_routed::{GroupLayout, fail, group_layout, validate},
};
use nxrt_ir::{DataType, Node, Shape, packed_routed::Op};

use super::{
    Backend, DeviceGraph, diagnostic,
    packed_codecs::flat_program,
    region::builder::{Api, Builder, WordFormat, word_grid},
    word_buffer::{WordInput, with_word_output},
};

pub(super) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "GroupedMatMul"
}

fn operation(node: &Node, opset: u64) -> Result<Op> {
    if opset < 29
        || !matches!(
            node.inputs(),
            [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), _]
        )
        || !matches!(node.outputs(), [Some(_)])
        || node.attributes.keys().any(|key| key != "transB")
    {
        return Err(EpError::KernelFailed(
            "ML Drift GroupedMatMul: use opset 29 or later, with X, weights, group_indices, optional bias and one output".into()
        ));
    }
    Op::from_node(node).map_err(EpError::KernelFailed)
}

fn storage(dtype: DataType) -> Option<i32> {
    match dtype {
        DataType::Float32 => Some(0),
        DataType::Float16 if cfg!(target_endian = "little") => Some(1),
        DataType::BFloat16 if cfg!(target_endian = "little") => Some(2),
        _ => None,
    }
}

pub(super) fn admit(node: &Node, opset: u64, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let op = operation(node, opset)?;
    op.validate_dtypes(dtypes).map_err(EpError::KernelFailed)?;
    if dtypes.first().copied().and_then(storage).is_none() {
        return Err(fail(
            op,
            "bind FP32, FP16 or BF16 inputs for the Drift GPU projection",
        ));
    }
    for (index, (name, rank)) in [("X", 2), ("weights", 3), ("group_indices", 2), ("bias", 2)]
        .into_iter()
        .enumerate()
    {
        if node.inputs().get(index).is_some_and(Option::is_some)
            && shapes.get(index).is_none_or(|shape| shape.len() != rank)
        {
            return Err(fail(op, format_args!("{name} must have rank {rank}")));
        }
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, opset: u64, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(GroupedMatMul {
        op: operation(node, opset)?,
        backend,
        compiled: Mutex::new(None),
    }))
}

const MAX_ELEMENTS: usize = (i32::MAX - 3) as usize;

struct GroupedMatMul {
    op: Op,
    backend: Arc<Backend>,
    compiled: Mutex<Option<([i32; 8], DeviceGraph)>>,
}

pub(super) fn input_bytes<'a>(op: Op, input: &'a TensorView, name: &str) -> Result<&'a [u8]> {
    if !input.is_contiguous() || !input.device.is_host_accessible() {
        return Err(fail(
            op,
            format_args!("bind {name} as a dense host-accessible tensor"),
        ));
    }
    let count = input.validate()?;
    if count == 0 {
        return Ok(&[]);
    }
    if count > MAX_ELEMENTS || input.byte_size() > isize::MAX as usize {
        return Err(fail(
            op,
            format_args!("{name} exceeds signed GPU indexing limits"),
        ));
    }
    // SAFETY: tensor validation and the dense host layout cover all the borrowed bytes.
    Ok(unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) })
}

// Only call before dispatch or after a completed validation fence. A rejected
// value leaves the workspace reusable, unlike a failed upload or kernel.
pub(crate) fn validate_route(
    context: impl std::fmt::Display,
    index: usize,
    route: i64,
    groups: usize,
    skip: bool,
) -> Result<()> {
    if (skip && route == -1) || usize::try_from(route).is_ok_and(|id| id < groups) {
        return Ok(());
    }
    Err(EpError::InvalidTensorData {
        reason: format!(
            "{context}: group_indices[{index}] is {route}; select a group in [0, {groups}){}",
            if skip {
                " or use -1 to skip this route"
            } else {
                ""
            }
        ),
    })
}

pub(super) fn routes(
    op: Op,
    input: &TensorView,
    layout: GroupLayout,
    skip: bool,
) -> Result<Vec<i32>> {
    let bytes = input_bytes(op, input, "group_indices")?;
    let mut routes = Vec::new();
    if layout.lanes != 0 {
        routes.try_reserve_exact(layout.routes).map_err(|error| {
            fail(
                op,
                format_args!("cannot allocate group index buffer: {error}"),
            )
        })?;
    }
    for (index, word) in bytes.chunks_exact(input.dtype.byte_size()).enumerate() {
        let route = match input.dtype {
            DataType::Int32 => i64::from(i32::from_ne_bytes(word.try_into().expect("one INT32"))),
            DataType::Int64 => i64::from_ne_bytes(word.try_into().expect("one INT64")),
            _ => return Err(fail(op, "group_indices must be INT32 or INT64")),
        };
        validate_route(op.name(), index, route, layout.groups, skip)?;
        if layout.lanes != 0 {
            // The descriptor checks that all admissible groups fit i32.
            routes.push(route as i32);
        }
    }
    Ok(routes)
}

impl GroupedMatMul {
    fn geometry(&self, layout: GroupLayout, storage: i32) -> Result<[i32; 8]> {
        let geometry = [
            layout.k,
            layout.n,
            layout.groups,
            layout.selections,
            layout.routes,
        ];
        if layout.lanes > MAX_ELEMENTS || geometry.iter().any(|&dim| dim > MAX_ELEMENTS) {
            return Err(fail(
                self.op,
                "projection dimensions exceed signed GPU indexing limits",
            ));
        }
        Ok([
            layout.k as i32,
            layout.n as i32,
            layout.groups as i32,
            layout.selections as i32,
            layout.routes as i32,
            i32::from(layout.transposed),
            i32::from(layout.bias),
            storage,
        ])
    }
}

impl Kernel for GroupedMatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        validate(self.op, inputs, outputs)?;
        let [output] = outputs else {
            return Err(fail(self.op, "bind one output"));
        };
        let layout = group_layout(self.op, inputs, output)?;
        if layout.lanes == 0 {
            // Even an empty projection can have nonempty routing indices.
            routes(self.op, &inputs[2], layout, false)?;
            return Ok(());
        }
        let storage = storage(inputs[0].dtype)
            .ok_or_else(|| fail(self.op, "use FP32, FP16 or BF16 for Drift GPU execution"))?;
        let descriptor = self.geometry(layout, storage)?;
        let routes = routes(self.op, &inputs[2], layout, false)?;
        if !output.is_contiguous() || !output.device.is_host_accessible() {
            return Err(fail(self.op, "bind a dense host-accessible output"));
        }
        output.validate()?;
        let mut sources = Vec::with_capacity(3);
        if layout.k != 0 {
            sources.push(WordInput::new(input_bytes(self.op, &inputs[0], "X")?));
            sources.push(WordInput::new(input_bytes(self.op, &inputs[1], "weights")?));
        }
        if layout.bias {
            sources.push(WordInput::new(input_bytes(self.op, &inputs[3], "bias")?));
        }
        let pointers: Vec<_> = std::iter::once(routes.as_ptr().cast())
            .chain(sources.iter().map(|input| input.as_ptr().cast()))
            .collect();
        let mut error = [0; 1024];
        let mut cache = self.compiled.lock().map_err(|_| {
            fail(
                self.op,
                "compiled GPU graph lock is poisoned; recreate the Session",
            )
        })?;
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == descriptor => graph,
            _ => {
                let handle = compile(&self.backend.builder_api, descriptor)?;
                &cache
                    .insert((
                        descriptor,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: source buffers span the compiled ports and output is exclusively writable.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let status = graph
                        .handle
                        .run(&pointers, &[destination.cast()], &mut error);
                    if status != 0 {
                        return Err(diagnostic("execute GroupedMatMul", &error));
                    }
                    Ok(())
                },
            )
        }
    }
}

fn compile(
    api: &Api,
    [
        reduction,
        width,
        groups,
        selections,
        routes,
        transposed,
        bias,
        storage,
    ]: [i32; 8],
) -> Result<crate::drift::HostExecutable> {
    let count = |dims: &[i32]| {
        dims.iter()
            .try_fold(1i32, |n, &d| n.checked_mul(d))
            .filter(|&n| (1..=i32::MAX - 3).contains(&n))
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift GroupedMatMul tensor exceeds GPU indexing limits".into(),
                )
            })
    };
    let format = match storage {
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => None,
    };
    let mut builder = Builder::new(api)?;
    let indices = builder.word_input([1, 1, 1, routes])?;
    let lanes = count(&[routes, width])?;
    let shape = [1, 1, 1, lanes];
    let grid = word_grid(lanes as usize);
    let mut inputs = vec![(c"indices", indices)];
    if reduction != 0 {
        inputs.push((
            c"x",
            builder.flat_float_input(count(&[routes / selections, reduction])?, format)?,
        ));
        inputs.push((
            c"weights",
            builder.flat_float_input(count(&[groups, reduction, width])?, format)?,
        ));
    }
    let code = projection_shader(grid, width, selections, reduction, transposed != 0, 1, None);
    let mut output = builder.named_shader_grid(&inputs, shape, Some(grid), &code)?;
    if bias != 0 {
        let bias = builder.flat_float_input(count(&[groups, width])?, format)?;
        if let Some(format) = format
            && reduction != 0
        {
            // Preserve the MatMul rounding point before the optional ONNX Add.
            let packed = builder.cast_float16_words(output, lanes, format, false)?;
            output = builder.cast_float16_words(packed, lanes, format, true)?;
        }
        let code = flat_program(grid, &[BIAS]).replace("args.width", &width.to_string());
        output = builder.named_shader_grid(
            [(c"x", output), (c"indices", indices), (c"bias", bias)],
            shape,
            Some(grid),
            &code,
        )?;
    }
    builder.finish_flat_float(output, lanes, format)
}

// Standalone dispatch passes one validated word per route. Whole graphs
// reuse the checked [expert, token] pairs produced by the GPU route shader.
fn projection_shader(
    grid: [i32; 3],
    width: i32,
    selections: i32,
    reduction: i32,
    transposed: bool,
    route_stride: i32,
    packed: Option<DataType>,
) -> String {
    let mut code = flat_program(grid, &[START]);
    if reduction != 0 {
        code.push_str(DOT_START);
        code.push_str(if transposed {
            "      int w_index = weight_base + column * args.reduction + k;\n"
        } else {
            "      int w_index = weight_base + k * args.width + column;\n"
        });
        if let Some(dtype) = packed {
            use crate::region::word_cast_shader::{UNPACK_BF16, UNPACK_F16, half_bits};
            code.push_str(&format!(
                "      uint bits = {};\n",
                half_bits("weights", "w_index")
            ));
            code.push_str(if dtype == DataType::BFloat16 {
                UNPACK_BF16
            } else {
                UNPACK_F16
            });
            code.push_str("      float w = ucl::Reinterpret<uint, float>(widened);\n");
        } else {
            code.push_str("      float w = args.weights.Read(0, 0, w_index / 4)[w_index % 4];\n");
        }
        code.push_str(DOT_END);
    }
    code.push_str("  args.output.Write(value, 0, 0, slice);\n}\n");
    code.replace("args.width", &width.to_string())
        .replace("args.selections", &selections.to_string())
        .replace("args.reduction", &reduction.to_string())
        .replace("args.route_stride", &route_stride.to_string())
}

const START: &str = r#"
  float4 value = ucl::Init<float4>(0.0f);
"#;

const DOT_START: &str = r#"
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int route = index / args.width;
    int column = index % args.width;
    int token = route / args.selections;
    int word = route * args.route_stride;
    int group = args.indices.Read(0, 0, word / 4)[word % 4];
    int weight_base = group * args.width * args.reduction;
    float sum = 0.0f;
    for (int k = 0; k < args.reduction; ++k) {
      int x_index = token * args.reduction + k;
"#;

const DOT_END: &str = r#"
      float x = args.x.Read(0, 0, x_index / 4)[x_index % 4];
      sum += x * w;
    }
    value[lane] = sum;
  }
"#;

const BIAS: &str = r#"
  float4 result = args.x.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int route = index / args.width;
    int group = args.indices.Read(0, 0, route / 4)[route % 4];
    int b = group * args.width + index % args.width;
    result[lane] += args.bias.Read(0, 0, b / 4)[b % 4];
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

// Keep arbitrary runtime banks on the standalone path. Static or converted
// weights can stay resident alongside the rest of a routed graph.
pub(crate) fn supports_graph(graph: &nxrt_ir::Graph, node: &Node) -> bool {
    let [Some(x), Some(bank), Some(ids)] = node.inputs() else {
        return false;
    };
    let [Some(y)] = node.outputs() else {
        return false;
    };
    let w = graph.value(*bank);
    operation(node, graph.effective_opset(node).unwrap_or_default()).is_ok()
        && (graph.is_constant_initializer(*bank)
            || w.producer().is_some_and(|id| {
                let cast = graph.node(id);
                cast.is_default_domain() && cast.op_type == "Cast"
            }))
        && [(*x, 2), (*bank, 3), (*y, 3)]
            .into_iter()
            .all(|(id, rank)| {
                graph.value(id).dtype() == DataType::Float32
                    && graph.value(id).shape().len() == rank
            })
        && graph.value(*ids).dtype() == DataType::Int64
        && graph.value(*ids).shape().len() == 2
}

// Each subgroup owns four adjacent output columns of one checked route.
// A lane widens eight consecutive BF16 values per column, reusing both
// activation vectors. No partial sums or decoded bank leave the subgroup.
const ROUTED_BF16: &str = r#"
MAIN_FUNCTION($0) {
  int lane = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<1>();
  if (slice >= args.output.Slices()) return;
  int route = slice * 4 / args.width;
  int column = slice * 4 % args.width;
  int group = args.indices.Read(0, 0, route / 2)[(route % 2) * 2];
  int row = (group * args.width + column) * (args.reduction / 8);
  int token = (route / args.selections) * (args.reduction / 4);
  float4 sums = ucl::Init<float4>(0.0f);
  for (int i = lane; i < args.reduction / 8; i += 32) {
    float4 a = args.x.Read(0, 0, token + 2*i);
    float4 b = args.x.Read(0, 0, token + 2*i + 1);
    for (int c = 0; c < 4; ++c) {
      int4 words = args.weights.Read(0, 0, row + c * (args.reduction / 8) + i);
      for (int j = 0; j < 4; ++j) {
        uint bits = ucl::Reinterpret<int, uint>(words[j]);
        sums[c] += (j < 2 ? a : b)[(j % 2)*2] * ucl::Reinterpret<uint, float>(bits << 16u);
        sums[c] += (j < 2 ? a : b)[(j % 2)*2+1] * ucl::Reinterpret<uint, float>(bits & 0xffff0000u);
      }
    }
  }
  for (int c = 0; c < 4; ++c) sums[c] = ucl::SubGroupReduceAdd(sums[c]);
  if (lane == 0) args.output.Write(sums, 0, 0, slice);
}
"#;

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph(
    builder: &mut crate::drift::builder::Builder,
    subgroup: bool,
    packed: Option<DataType>,
    node: &Node,
    version: u64,
    inputs: &[crate::drift::builder::Value],
    facts: &[nxrt_ep_api::TensorMetadata<'_>],
    output_shape: &[usize],
    expected: crate::drift::builder::Tensor,
) -> Result<(
    crate::drift::builder::Value,
    super::packed_grouped::RouteCheck,
)> {
    use crate::drift::builder::{Scalar, Tensor};
    let op = operation(node, version)?;
    let [x, bank, indices] = inputs else {
        return Err(fail(op, "expected three dense projection inputs"));
    };
    let layout = nxrt_ep_api::packed_routed::group_metadata_layout(
        op,
        facts,
        &[nxrt_ep_api::OutputMetadata::tensor(
            DataType::Float32,
            output_shape,
        )],
    )?;
    let extent = |n: usize| {
        if (1..=MAX_ELEMENTS).contains(&n) {
            Ok(n as i32)
        } else {
            Err(fail(op, "invalid dense projection GPU extent"))
        }
    };
    let x = builder.reshape(x, [1, 1, 1, extent(facts[0].shape.iter().product())?])?;
    let elements = extent(facts[1].shape.iter().product())?;
    let words = if packed.is_some() {
        elements / 2
    } else {
        elements
    };
    let bank = builder.reshape(bank, [1, 1, 1, words])?;
    let indices = builder.reshape(indices, [1, 1, 1, extent(layout.routes.saturating_mul(2))?])?;
    let (routes, check) =
        super::packed_grouped::checked_routes(builder, &indices, layout, 2, false)?;
    let lanes = extent(layout.lanes)?;
    let width = extent(layout.n)?;
    let k = extent(layout.k)?;
    let selections = extent(layout.selections)?;
    enum Projection {
        Bf16Subgroup,
        General,
    }
    let choice = nxrt_ep_api::registry::select_kernel(
        &[Projection::Bf16Subgroup, Projection::General],
        |kernel| match kernel {
            Projection::Bf16Subgroup => {
                subgroup
                    && packed == Some(DataType::BFloat16)
                    && layout.transposed
                    && width % 4 == 0
                    && k % 8 == 0
                    && k >= 256
                    && lanes / 4 <= 65535
            }
            Projection::General => true,
        },
    )
    .expect("general projection is unconditional");
    let (code, grid, local) = match choice.implementation {
        Projection::Bf16Subgroup => {
            let code = ROUTED_BF16
                .replace("args.width", &width.to_string())
                .replace("args.reduction", &k.to_string())
                .replace("args.selections", &selections.to_string());
            (code, [32, lanes as u32 / 4, 1], Some([32, 1, 1]))
        }
        Projection::General => {
            let grid = word_grid(lanes as usize);
            (
                projection_shader(grid, width, selections, k, layout.transposed, 2, packed),
                grid.map(|n| n as u32),
                None,
            )
        }
    };
    // SAFETY: checked routes clamp invalid IDs before reading the bank. The
    // validated layout bounds all flat offsets and each slice has one writer.
    let out = unsafe {
        builder.shader(
            &code,
            &[(c"indices", &routes), (c"x", &x), (c"weights", &bank)],
            &[(c"output", Tensor::new([1, 1, 1, lanes], Scalar::F32)?)],
            Some(grid),
            local,
        )
    }?;
    Ok((builder.reshape(&out[0], expected.shape())?, check))
}
