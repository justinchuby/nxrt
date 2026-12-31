//! Forward dense views, copy contiguous runs on shared storage, and
//! specialize a cached ML Drift graph for remaining strided slices.

use super::{Backend, DeviceGraph, bhwc, diagnostic, region::builder};
use nxrt_ep_api::slice::{SliceAxisPlan, slice_axes_steps, slice_plan};
use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, Node, Shape};
use std::sync::{Arc, Mutex};

pub(super) fn is_slice(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "Slice"
        && opset >= 10
        && matches!(node.inputs(), [Some(_), Some(_), Some(_), ..])
        && node.inputs().len() <= 5
        && node.outputs().len() == 1
        && node.attributes.is_empty()
}

// Only known extents constrain admission. The concrete vector lengths
// are checked again for each plan, including forwarded views.
fn compatible_bounds(node: &Node, rank: usize, shapes: &[Shape]) -> bool {
    if rank == 0 || shapes.len() != node.inputs().len() {
        return false;
    }
    let mut known = None;
    for (slot, shape) in node.inputs().iter().zip(shapes).skip(1) {
        if slot.is_none() {
            continue;
        }
        let [dim] = shape.as_slice() else {
            return false;
        };
        if let Some(n) = dim.as_static() {
            if n > rank || known.is_some_and(|prev| prev != n) {
                return false;
            }
            known = Some(n);
        }
    }
    true
}

fn supported_type(dtype: DataType) -> bool {
    matches!(
        dtype,
        DataType::Float32
            | DataType::Float16
            | DataType::BFloat16
            | DataType::Uint8
            | DataType::Int32
    ) || (cfg!(target_endian = "little") && dtype == DataType::Int64)
}

pub(super) fn supports(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let Some(data) = shapes.first() else {
        return false;
    };
    compatible_bounds(node, data.len(), shapes)
        && super::checked_dims(
            &data
                .iter()
                .filter_map(|dim| dim.as_static())
                .filter(|&extent| extent != 0)
                .collect::<Vec<_>>(),
        )
        .is_some()
        && dtypes.len() == node.inputs().len()
        && supported_type(dtypes[0])
        && node.inputs()[1..]
            .iter()
            .zip(&dtypes[1..])
            .all(|(slot, &kind)| slot.is_none() || kind == DataType::Int64)
}

fn bound_count(shape: &[usize], rank: usize) -> Result<usize> {
    match shape {
        &[count] if count <= rank => Ok(count),
        _ => Err(EpError::KernelFailed(format!(
            "ML Drift Slice starts has shape {shape:?}, supply a vector with at most {rank} entries for rank {rank} data"
        ))),
    }
}

fn bounds<'a>(input: &TensorView<'a>, len: usize, label: &str) -> Result<&'a [i64]> {
    let data = input.data_ptr::<i64>();
    if input.dtype != DataType::Int64
        || input.shape != [len]
        || !input.device.device_type.is_host_accessible()
        || !input.is_contiguous()
        || input.is_absent()
        || (len != 0 && (data.is_null() || !data.is_aligned()))
    {
        return Err(EpError::KernelFailed(format!(
            "ML Drift Slice {label} requires a dense host INT64 vector of length {len}, got {:?} {:?}",
            input.dtype, input.shape
        )));
    }
    input.validate()?;
    if len == 0 {
        return Ok(&[]);
    }
    // SAFETY: The validated contiguous INT64 view provides exactly len elements.
    Ok(unsafe { std::slice::from_raw_parts(data, len) })
}

pub(super) struct SliceKernel {
    backend: Arc<Backend>,
    compiled: Mutex<Option<CompiledSlice>>,
}

struct CompiledSlice {
    plan: Vec<SliceAxisPlan>,
    input: Vec<usize>,
    dtype: DataType,
    graph: DeviceGraph,
}

impl SliceKernel {
    pub(super) fn new(backend: Arc<Backend>) -> Self {
        Self {
            backend,
            compiled: Mutex::new(None),
        }
    }

    fn plan(&self, inputs: &[TensorView<'_>]) -> Result<Vec<SliceAxisPlan>> {
        let [source, starts, ends, optional @ ..] = inputs else {
            return Err(EpError::KernelFailed(
                "ML Drift Slice requires data, starts, and ends".into(),
            ));
        };
        let input_shape = source.shape;
        if input_shape.is_empty() {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Slice requires nonscalar data, got {input_shape:?}"
            )));
        }
        let count = bound_count(starts.shape, input_shape.len())?;
        let starts = bounds(starts, count, "starts")?;
        let ends = bounds(ends, count, "ends")?;
        let read_optional = |position: usize, label: &str| {
            optional
                .get(position)
                .filter(|view| !view.is_absent())
                .map(|view| bounds(view, count, label))
                .transpose()
        };
        let (axes, steps) =
            slice_axes_steps(count, read_optional(0, "axes")?, read_optional(1, "steps")?);
        slice_plan(input_shape, starts, ends, &axes, &steps)
    }
}

fn contiguous_start(input: &[usize], output: &[usize], plan: &[SliceAxisPlan]) -> Option<usize> {
    if input.len() != plan.len() || output.len() != plan.len() || output.contains(&0) {
        return None;
    }
    let mut offset = 0usize;
    let mut source_stride = 1usize;
    let mut output_stride = 1usize;
    for ((&extent, &count), axis) in input.iter().zip(output).zip(plan).rev() {
        if count != axis.count || (count > 1 && (axis.step != 1 || source_stride != output_stride))
        {
            return None;
        }
        let start = usize::try_from(axis.start).ok()?;
        offset = offset.checked_add(start.checked_mul(source_stride)?)?;
        source_stride = source_stride.checked_mul(extent)?;
        output_stride = output_stride.checked_mul(count)?;
    }
    Some(offset)
}

// A unit-step cut that preserves complete inner rows needs only bulk
// copies. Its changing bounds should never specialize a GPU program.
// Also cover a single contiguous subrange when the caller needs a copy.
fn dense_runs(input: &[usize], output: &[usize], plan: &[SliceAxisPlan]) -> bool {
    contiguous_start(input, output, plan).is_some()
        || (input.last().is_some_and(|&n| n > 1)
            && input.last() == output.last()
            && plan.iter().all(|axis| axis.step == 1))
}

impl Kernel for SliceKernel {
    fn forwarded_input(
        &self,
        inputs: &[TensorView<'_>],
        output_shape: &[usize],
    ) -> Option<(usize, usize)> {
        let source = inputs.first()?;
        if source.is_absent()
            || !source.is_contiguous()
            || !source.device.is_host_accessible()
            || !supported_type(source.dtype)
        {
            return None;
        }
        source.validate().ok()?;
        let plan = self.plan(inputs).ok()?;
        let offset = contiguous_start(source.shape, output_shape, &plan)?
            .checked_mul(source.dtype.byte_size())?;
        Some((0, offset))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.first().is_some_and(|x| {
            matches!(
                x.dtype,
                DataType::Float16 | DataType::BFloat16 | DataType::Uint8 | DataType::Int32
            )
        }) {
            // Packed codes and group indices need exact integer copies. Preserve
            // payload bits and copy only the selected runs on shared storage.
            // SAFETY: Kernel execution supplies live, initialized inputs and
            // writable outputs. The helper checks host access and overlap.
            return unsafe { nxrt_ep_api::tensor::host_slice::copy_slice(inputs, outputs) };
        }
        let plan = self.plan(inputs)?;
        let source = &inputs[0];
        let input_shape = source.shape;
        let output_shape: Vec<_> = plan.iter().map(|axis| axis.count).collect();

        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift Slice requires one output".into(),
            ));
        };
        if !supported_type(source.dtype)
            || source.is_absent()
            || !source.is_contiguous()
            || !source.device.device_type.is_host_accessible()
            || output.dtype != source.dtype
            || output.shape != output_shape
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Slice expected dense {:?} input {input_shape:?} and output {output_shape:?}",
                source.dtype
            )));
        }
        if output_shape.contains(&0) {
            return Ok(());
        }
        if dense_runs(input_shape, &output_shape, &plan) {
            // SAFETY: execution supplies live initialized inputs and a writable
            // result. The shared helper validates spans and stages overlap.
            return unsafe { nxrt_ep_api::tensor::host_slice::copy_slice(inputs, outputs) };
        }
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift Slice graph lock was poisoned".into()))?;
        if cache.as_ref().is_none_or(|cached| {
            cached.plan != plan || cached.input != input_shape || cached.dtype != source.dtype
        }) {
            *cache = Some(CompiledSlice {
                graph: DeviceGraph {
                    handle: if source.dtype == DataType::Int64 || input_shape.len() > 4 {
                        compile_words(
                            &self.backend,
                            input_shape,
                            &output_shape,
                            &plan,
                            source.dtype.byte_size() / 4,
                        )?
                    } else {
                        compile_float(&self.backend, input_shape, &plan)?
                    },
                    backend: Arc::clone(&self.backend),
                },
                plan,
                input: input_shape.to_vec(),
                dtype: source.dtype,
            });
        }
        let compiled = cache
            .as_ref()
            .expect("Slice graph compiled for the validated operands");
        source.validate()?;
        output.validate()?;
        let src = source.data_ptr::<u32>();
        let dst = output.data_ptr_mut::<u32>();
        if src.is_null() || !src.is_aligned() || dst.is_null() || !dst.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift Slice needs aligned input and output words".into(),
            ));
        }
        let mut error = [0; 1024];
        // SAFETY: validated spans match the compiled graph and outlive the run.
        let status = unsafe {
            compiled
                .graph
                .handle
                .run(&[src.cast()], &[dst.cast()], &mut error)
        };
        if status != 0 {
            return Err(diagnostic("execute Slice", &error));
        }
        Ok(())
    }
}

fn compile_float(
    backend: &Backend,
    input_shape: &[usize],
    plan: &[SliceAxisPlan],
) -> Result<crate::drift::HostExecutable> {
    let mut starts = [0; 4];
    let mut steps = [1; 4];
    let mut counts = [1; 4];
    let padding = 4 - plan.len();
    for (axis, facts) in plan.iter().enumerate() {
        starts[axis + padding] = facts.start as i32;
        counts[axis + padding] = facts.count as i32;
        // A singleton never uses its step. For two or more elements,
        // every step fits inside the admitted source dimension.
        steps[axis + padding] = if facts.count == 1 {
            1
        } else {
            facts.step as i32
        };
    }
    let input_dims = bhwc(input_shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "ML Drift Slice input shape {input_shape:?} exceeds the device geometry"
        ))
    })?;
    builder::slice(&backend.builder_api, input_dims, starts, steps, counts)
}

fn compile_words(
    backend: &Backend,
    input: &[usize],
    output: &[usize],
    plan: &[SliceAxisPlan],
    width: usize,
) -> Result<crate::drift::HostExecutable> {
    use std::fmt::Write;

    let invalid = || {
        EpError::KernelFailed(format!(
            "ML Drift Slice cannot bind {input:?} → {output:?}: word geometry exceeds the device range"
        ))
    };
    let words = |shape| {
        nxrt_ir::checked_numel(shape)
            .and_then(|n| n.checked_mul(width))
            .filter(|&n| n <= (i32::MAX - 3) as usize && n != 0)
            .ok_or_else(invalid)
    };
    let input_words = words(input)?;
    let output_words = words(output)?;
    let grid = builder::word_grid(output_words);
    let [gx, gy, _] = grid;
    let mut shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int slice = (ucl::GetGlobalId<2>() * {gy} + ucl::GetGlobalId<1>()) * {gx} + ucl::GetGlobalId<0>();
  if (slice >= args.output.Slices()) return;
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; lane += {width}) {{
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) break;
    int coord = word / {width};
    int source = 0;
"#
    );
    let strides = nxrt_ir::compute_contiguous_strides(input).map_err(|_| invalid())?;
    for (facts, stride) in plan.iter().zip(strides).rev() {
        let start = facts.start;
        let count = facts.count;
        let step = if count == 1 { 1 } else { facts.step };
        writeln!(
            shader,
            "    source += ({start} + (coord % {count}) * ({step})) * {stride}; coord /= {count};"
        )
        .unwrap();
    }
    shader.push_str(if width == 2 {
        r#"
    int src = source * 2;
    int4 packed_word = args.source.Read(0, 0, src / 4);
    result[lane] = packed_word[src % 4];
    result[lane + 1] = packed_word[src % 4 + 1];"#
    } else {
        r#"
    result[lane] = args.source.Read(0, 0, source / 4)[source % 4];"#
    });
    shader.push_str("\n  }\n  args.output.Write(result, 0, 0, slice);\n}\n");
    builder::word_shader_grid(
        &backend.builder_api,
        [(c"source", [1, 1, 1, input_words as i32])],
        [1, 1, 1, output_words as i32],
        Some(grid),
        &shader,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbolic_bounds_still_check_known_lengths_and_runtime_rank() {
        use nxrt_ir::{Dim, NodeId, SymbolId, ValueId};
        let node = Node::new(
            NodeId(0),
            "Slice",
            (0..5).map(|i| Some(ValueId(i))).collect(),
            vec![ValueId(5)],
        );
        let sym = Dim::Symbolic(SymbolId(0));
        let one = Dim::Static(1);
        let mut shapes = [vec![sym, one], vec![sym], vec![one], vec![one], vec![sym]];
        let mut types = [DataType::Int64; 5];
        for dtype in [
            DataType::Uint8,
            DataType::Int32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float32,
            DataType::Int64,
        ] {
            types[0] = dtype;
            assert!(supports(&node, &shapes, &types));
        }
        shapes[0] = vec![sym, one, one, one, one, one];
        assert!(supports(&node, &shapes, &types));
        shapes[0] = vec![];
        assert!(!supports(&node, &shapes, &types));
        shapes[0] = vec![sym, one];
        types[0] = DataType::String;
        assert!(!supports(&node, &shapes, &types));
        types[0] = DataType::Float32;
        shapes[3] = vec![Dim::Static(2)];
        assert!(!supports(&node, &shapes, &types));
        shapes[3] = vec![one, one];
        assert!(!supports(&node, &shapes, &types));
        assert_eq!(bound_count(&[0], 2).unwrap(), 0);
        assert_eq!(bound_count(&[2], 2).unwrap(), 2);
        assert!(
            bound_count(&[3], 2)
                .unwrap_err()
                .to_string()
                .contains("at most 2")
        );
        assert!(bound_count(&[], 2).is_err());
    }

    #[test]
    fn dense_runs_preserve_inner_rows_across_runtime_bounds() {
        let shape = [2, 3, 11, 7];
        for end in [1, 3, 9, 11] {
            let plan = slice_plan(&shape, &[0], &[end], &[2], &[1]).unwrap();
            let output = [2, 3, end as usize, 7];
            assert!(dense_runs(&shape, &output, &plan));
            assert_eq!(
                contiguous_start(&shape, &output, &plan).is_some(),
                end == 11
            );
        }
        for (axis, start, end, step) in [(2, 0, 10, 2), (2, 10, 0, -1), (3, 1, 4, 1)] {
            let plan = slice_plan(&shape, &[start], &[end], &[axis], &[step]).unwrap();
            let output: Vec<_> = plan.iter().map(|p| p.count).collect();
            assert!(!dense_runs(&shape, &output, &plan));
        }
        let flat = slice_plan(&[12], &[3], &[7], &[0], &[1]).unwrap();
        assert!(dense_runs(&[12], &[4], &flat));
    }

    #[test]
    fn only_dense_slice_ranges_can_forward_storage() {
        let single_row = slice_plan(&[3, 4], &[2, 1], &[3, 4], &[0, 1], &[1, 1]).unwrap();
        assert_eq!(contiguous_start(&[3, 4], &[1, 3], &single_row), Some(9));
        let full_rows = slice_plan(&[3, 4], &[1], &[3], &[0], &[1]).unwrap();
        assert_eq!(contiguous_start(&[3, 4], &[2, 4], &full_rows), Some(4));
        let partial_rows = slice_plan(&[3, 4], &[1], &[3], &[1], &[1]).unwrap();
        assert_eq!(contiguous_start(&[3, 4], &[3, 2], &partial_rows), None);
        let reverse = slice_plan(&[4], &[3], &[0], &[0], &[-1]).unwrap();
        assert_eq!(contiguous_start(&[4], &[3], &reverse), None);
    }
}
