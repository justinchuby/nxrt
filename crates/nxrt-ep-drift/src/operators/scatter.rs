use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{
    DataType, Node, Shape, checked_numel, compute_contiguous_strides,
    scatter::{ScatterReduction, validate_nd_index_type},
};

use super::{
    Backend, DeviceGraph, diagnostic, normalize_indices, region::builder::word_shader,
    words_per_element,
};

enum Indexing {
    Cache {
        batch: usize,
        prefix: usize,
        capacity: usize,
        sequence: usize,
        inner: usize,
        circular: bool,
    },
    Elements {
        axis: usize,
        update_steps: Vec<i64>,
    },
    Tuples {
        depth: usize,
        count: usize,
        slice_len: usize,
        opset: u64,
    },
}

pub(super) fn is_scatter_elements(node: &Node, opset: u64) -> bool {
    node.is_default_domain() && node.op_type == "ScatterElements" && opset >= 11
}

pub(crate) fn is_tensor_scatter(node: &Node, opset: u64) -> bool {
    node.is_default_domain() && node.op_type == "TensorScatter" && opset >= 24
}

pub(crate) fn tensor_scatter_axis_mode(node: &Node, rank: usize) -> Option<(usize, bool)> {
    if node
        .attributes
        .keys()
        .any(|attr| !matches!(attr.as_str(), "axis" | "mode"))
    {
        return None;
    }
    let raw_axis = match node.attr("axis") {
        Some(axis) => axis.as_int()?,
        None => -2,
    };
    let circular = match node.attr("mode") {
        None => false,
        Some(mode) => match mode.as_str()? {
            "linear" => false,
            "circular" => true,
            _ => return None,
        },
    };
    let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank).ok()?[0];
    if axis == 0 {
        return None;
    }
    Some((axis, circular))
}

pub(crate) fn elements_axis(node: &Node, rank: usize) -> Option<usize> {
    let raw_axis = match node.attr("axis") {
        Some(axis) => axis.as_int()?,
        None => 0,
    };
    Some(nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank).ok()?[0])
}

pub(super) fn is_indexed_scatter(node: &Node, opset: u64) -> bool {
    is_scatter_elements(node, opset)
        || (node.is_default_domain() && node.op_type == "ScatterND" && opset >= 11)
}

// updates.shape = indices.shape[:-1] + data.shape[depth..]. Ranks
// determine depth even when the final index extent is symbolic.
fn tuple_depth<T>(
    data: &[T],
    indices: &[T],
    updates: &[T],
    extent: impl Fn(&T) -> Option<usize>,
) -> Option<usize> {
    let (last, prefix) = indices.split_last()?;
    let depth = data
        .len()
        .checked_sub(updates.len().checked_sub(prefix.len())?)?;
    (!data.is_empty()
        && extent(last).is_none_or(|d| d == depth)
        && data[..depth]
            .iter()
            .filter_map(&extent)
            .all(|n| n <= i64::MAX as usize)
        && updates
            .iter()
            .zip(prefix.iter().chain(&data[depth..]))
            .all(|(u, d)| extent(u).zip(extent(d)).is_none_or(|(a, b)| a == b)))
    .then_some(depth)
}

// The standalone overwrite path links individual logical elements. Packed
// storage requires complete words at both boundaries, even for odd row sizes.
fn packed_lanes(name: &str, reduction: ScatterReduction, dtype: DataType) -> Option<i32> {
    if name != "ScatterElements" || reduction != ScatterReduction::None {
        return None;
    }
    match dtype {
        DataType::Float16 | DataType::BFloat16 => Some(2),
        DataType::Float8E4M3FN => Some(4),
        _ => None,
    }
}

pub(super) fn supports_indexed(
    node: &Node,
    opset: u64,
    shapes: &[Shape],
    dtypes: &[DataType],
) -> bool {
    let ([source, indices, updates], [data, DataType::Int32 | DataType::Int64, update]) =
        (shapes, dtypes)
    else {
        return false;
    };
    if data != update
        || !matches!(node.inputs(), [Some(_), Some(_), Some(_)])
        || !matches!(node.outputs(), [Some(_)])
    {
        return false;
    }
    let Ok(reduction) = ScatterReduction::parse(node, opset) else {
        return false;
    };
    let width = if let Some(lanes) = packed_lanes(&node.op_type, reduction, *data) {
        if ![source, updates].iter().all(|s| {
            s.iter()
                .try_fold(1usize, |n, d| n.checked_mul(d.as_static()?))
                .is_some_and(|n| n.is_multiple_of(lanes as usize))
        }) {
            return false;
        }
        Some(1)
    } else {
        scatter_word_width(reduction, *data)
    };
    let Some(width) = width else {
        return false;
    };
    let fits = |shape: &Shape| {
        shape
            .iter()
            .filter_map(|dim| dim.as_static())
            .try_fold(width as usize, |words, extent| {
                words
                    .checked_mul(extent)
                    .filter(|&words| words <= (i32::MAX - 3) as usize)
            })
            .is_some()
    };
    if !fits(source) || !fits(updates) {
        return false;
    }
    if node.op_type == "ScatterND" {
        return node.attributes.keys().all(|k| k == "reduction")
            && validate_nd_index_type("ScatterND", opset, dtypes[1]).is_ok()
            && tuple_depth(source, indices, updates, |d| d.as_static()).is_some();
    }
    if node
        .attributes
        .keys()
        .any(|attr| !matches!(attr.as_str(), "axis" | "reduction"))
        || source.len() != indices.len()
        || indices.len() != updates.len()
    {
        return false;
    }
    let Some(axis) = elements_axis(node, source.len()) else {
        return false;
    };
    indices
        .iter()
        .zip(updates)
        .all(|(i, u)| i.as_static().zip(u.as_static()).is_none_or(|(i, u)| i == u))
        && source.iter().zip(indices).enumerate().all(|(dim, (s, i))| {
            dim == axis || s.as_static().zip(i.as_static()).is_none_or(|(s, i)| i <= s)
        })
}

// A serialized row update may replay without its original donated buffers.
// In that case each output slice owns both the history read and the write.
// Keep the common decode shader branch-free with respect to update length.
fn row_lookup(length: i32, extent: i32, stride: i32) -> String {
    if length == 1 {
        return format!(
            r#"
  int4 index = args.indices.Read(0, 0, 0);
  int selected = index.x;
  bool valid = index.y == (selected < 0 ? -1 : 0)
      && selected >= -{extent} && selected < {extent};
  if (valid && selected < 0) selected += {extent};
  bool hit = valid && (slice / {stride}) % {extent} == selected;
  int source_row = 0;"#
        );
    }
    format!(
        r#"
  bool valid = true;
  int source_row = -1;
  for (int u = 0; u < {length}; ++u) {{
    int4 pair = args.indices.Read(0, 0, u / 2);
    int selected = pair[2 * (u % 2)];
    bool ok = pair[2 * (u % 2) + 1] == (selected < 0 ? -1 : 0)
        && selected >= -{extent} && selected < {extent};
    valid = valid && ok;
    if (ok && selected < 0) selected += {extent};
    if (ok && (slice / {stride}) % {extent} == selected) source_row = u;
  }}
  bool hit = source_row >= 0;"#
    )
}

#[path = "scatter/elements.rs"]
mod elements;
pub(crate) use elements::*;

#[path = "scatter/tensor.rs"]
mod tensor;
pub(crate) use tensor::*;

pub(super) fn prepare_indexed(node: &Node, opset: u64, backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(DynamicScatter {
        node: node.clone(),
        opset,
        backend,
        compiled: Mutex::new(None),
    })
}

struct DynamicScatter {
    node: Node,
    opset: u64,
    backend: Arc<Backend>,
    compiled: Mutex<Option<ScatterKernel>>,
}

impl Kernel for DynamicScatter {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(format!(
                "ML Drift {} specialization lock is poisoned, rebuild the session",
                self.node.op_type
            ))
        })?;
        if let Some(kernel) = compiled.as_ref().filter(|kernel| {
            kernel
                .spec
                .shapes
                .iter()
                .map(Vec::as_slice)
                .eq(inputs.iter().map(|input| input.shape))
        }) {
            return kernel.execute(inputs, outputs);
        }
        let shapes: Vec<_> = inputs.iter().map(|input| input.shape.to_vec()).collect();
        let spec = Scatter::parse(&self.node, self.opset, &shapes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift {} cannot bind actual input shapes {shapes:?}; check axis, index depth and update dimensions",self.node.op_type
            ))
        })?;
        compiled
            .insert(spec.kernel(Arc::clone(&self.backend)))
            .execute(inputs, outputs)
    }
}

pub(super) struct Scatter {
    name: &'static str,
    shapes: Vec<Vec<usize>>,
    counts: [i32; 2],
    data_steps: Vec<i64>,
    indexing: Indexing,
    reduction: ScatterReduction,
}

impl Scatter {
    pub(super) fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type == "TensorScatter" {
            return Self::parse_cache(node, opset, shapes);
        }
        let (name, minimum_opset, allowed_attributes): (_, _, &[_]) = match node.op_type.as_str() {
            "Scatter" => ("Scatter", 9, &["axis"]),
            "ScatterElements" => ("ScatterElements", 11, &["axis", "reduction"]),
            "ScatterND" => ("ScatterND", 11, &["reduction"]),
            _ => return None,
        };
        if !node.is_default_domain()
            || opset < minimum_opset
            || !matches!(node.inputs(), [Some(_), Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|attr| !allowed_attributes.contains(&attr.as_str()))
        {
            return None;
        }
        let [data, indices, updates] = shapes else {
            return None;
        };
        let reduction = ScatterReduction::parse(node, opset).ok()?;
        if reduction == ScatterReduction::Mean {
            return None;
        }
        let indexing = if name != "ScatterND" {
            let axis = elements_axis(node, data.len())?;
            if indices != updates
                || indices.len() != data.len()
                || indices
                    .iter()
                    .zip(data)
                    .enumerate()
                    .any(|(d, (rows, bound))| d != axis && rows > bound)
                || data[axis] > i32::MAX as usize
            {
                return None;
            }
            Indexing::Elements {
                axis,
                update_steps: compute_contiguous_strides(updates).ok()?,
            }
        } else {
            let depth = tuple_depth(data, indices, updates, |&v| Some(v))?;
            let (_, prefix) = indices.split_last()?;
            Indexing::Tuples {
                depth,
                count: checked_numel(prefix)?,
                slice_len: checked_numel(&data[depth..])?,
                opset,
            }
        };
        Self::with_indexing(name, shapes, data, updates, indexing, reduction)
    }

    fn parse_cache(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if !node.is_default_domain()
            || opset < 24
            || !matches!(
                node.inputs(),
                [Some(_), Some(_)] | [Some(_), Some(_), Some(_)]
            )
            || !matches!(node.outputs(), [Some(_)])
            || node
                .attributes
                .keys()
                .any(|attr| !matches!(attr.as_str(), "axis" | "mode"))
        {
            return None;
        }
        let [data, update, write_indices @ ..] = shapes else {
            return None;
        };
        let raw_axis = match node.attr("axis") {
            Some(axis) => axis.as_int()?,
            None => -2,
        };
        let circular = match node.attr("mode") {
            None => false,
            Some(mode) => match mode.as_str()? {
                "linear" => false,
                "circular" => true,
                _ => return None,
            },
        };
        let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], data.len()).ok()?[0];
        if axis == 0
            || data.len() != update.len()
            || data[axis] == 0
            || update[axis] > data[axis]
            || data
                .iter()
                .zip(update)
                .enumerate()
                .any(|(dim, (a, b))| dim != axis && a != b)
            || !matches!(write_indices, [] | [_])
            || write_indices
                .first()
                .is_some_and(|indices| indices.as_slice() != [data[0]])
        {
            return None;
        }
        let indexing = Indexing::Cache {
            batch: data[0],
            prefix: checked_numel(&data[1..axis])?,
            capacity: data[axis],
            sequence: update[axis],
            inner: checked_numel(&data[axis + 1..])?,
            circular,
        };
        Self::with_indexing(
            "TensorScatter",
            shapes,
            data,
            update,
            indexing,
            ScatterReduction::None,
        )
    }

    fn with_indexing(
        name: &'static str,
        shapes: &[Vec<usize>],
        data: &[usize],
        updates: &[usize],
        indexing: Indexing,
        reduction: ScatterReduction,
    ) -> Option<Self> {
        let count = |shape: &[usize]| {
            i32::try_from(checked_numel(shape)?)
                .ok()
                .filter(|&n| n <= i32::MAX - 3)
        };
        Some(Self {
            name,
            shapes: shapes.to_vec(),
            counts: [count(data)?, count(updates)?],
            data_steps: compute_contiguous_strides(data).ok()?,
            indexing,
            reduction,
        })
    }

    fn link_counts(&self, dtype: DataType) -> Option<[i32; 2]> {
        if let Some(lanes) = packed_lanes(self.name, self.reduction, dtype) {
            return self
                .counts
                .iter()
                .all(|n| n % lanes == 0)
                .then_some(self.counts);
        }
        let width = scatter_word_width(self.reduction, dtype)?;
        let [data, updates] = self.counts;
        let counts = [data.checked_mul(width)?, updates.checked_mul(width)?];
        counts
            .iter()
            .all(|&count| count <= i32::MAX - 3)
            .then_some(counts)
    }

    pub(super) fn supports(&self, dtypes: &[DataType]) -> bool {
        if matches!(self.indexing, Indexing::Cache { .. }) {
            return matches!(dtypes, [data, update] | [data, update, DataType::Int64]
                if data == update && self.link_counts(*data).is_some());
        }
        if let Indexing::Tuples { opset, .. } = self.indexing
            && dtypes
                .get(1)
                .is_none_or(|&dtype| validate_nd_index_type("ScatterND", opset, dtype).is_err())
        {
            return false;
        }
        matches!(dtypes, [data, DataType::Int32 | DataType::Int64, updates]
            if data == updates && self.link_counts(*data).is_some())
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(self.kernel(backend))
    }

    fn kernel(self, backend: Arc<Backend>) -> ScatterKernel {
        ScatterKernel {
            spec: self,
            backend,
            graph: Mutex::new(None),
        }
    }
}

struct ScatterKernel {
    spec: Scatter,
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 2], DataType, DeviceGraph)>>,
}

impl Kernel for ScatterKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let failure =
            |reason: &str| EpError::KernelFailed(format!("ML Drift {}: {reason}", self.spec.name));
        let [output] = outputs else {
            return Err(failure("expected one output"));
        };
        let (data, updates, indices) = match (&self.spec.indexing, inputs) {
            (Indexing::Cache { .. }, [data, updates]) => (data, updates, None),
            (Indexing::Cache { .. }, [data, updates, indices]) => (data, updates, Some(indices)),
            (_, [data, indices, updates]) => (data, updates, Some(indices)),
            _ => {
                return Err(failure(
                    "input count does not match the compiled index operation",
                ));
            }
        };
        let mut dtypes = [DataType::Undefined; 3];
        for (slot, input) in dtypes.iter_mut().zip(inputs) {
            *slot = input.dtype;
        }
        if inputs.len() != self.spec.shapes.len()
            || !self.spec.supports(&dtypes[..inputs.len()])
            || inputs.iter().zip(&self.spec.shapes).any(|(input, shape)| {
                input.shape != shape
                    || input.is_absent()
                    || !input.is_contiguous()
                    || !input.device.device_type.is_host_accessible()
            })
            || output.shape != data.shape
            || output.dtype != data.dtype
            || !output.is_contiguous()
            || !output.device.device_type.is_host_accessible()
            || output.is_absent()
        {
            return Err(failure(
                "expected dense host tensors matching compiled shapes and supported dtypes",
            ));
        }
        for input in inputs {
            input.validate()?;
        }
        output.validate()?;
        let [count, update_count] = self
            .spec
            .link_counts(data.dtype)
            .ok_or_else(|| failure("tensor exceeds the backend word capacity"))?;
        let packed = packed_lanes(self.spec.name, self.spec.reduction, data.dtype);
        let width = packed
            .map(|_| 1)
            .or_else(|| words_per_element(data.dtype))
            .ok_or_else(|| failure("unsupported data width"))? as usize;
        let mut heads = vec![-1i32; count as usize];
        let mut next = vec![-1i32; update_count.max(1) as usize];
        let mut link_update = |target, update| {
            for word in 0..width {
                let destination = target * width + word;
                let source = update * width + word;
                next[source] = std::mem::replace(&mut heads[destination], source as i32);
            }
        };
        // Push updates in reverse so each reduction walks them in source order.
        match &self.spec.indexing {
            Indexing::Cache {
                batch,
                prefix,
                capacity,
                sequence,
                inner,
                circular,
            } if update_count != 0 => {
                let bounds = TensorScatterBounds {
                    capacity: *capacity,
                    sequence: *sequence,
                    circular: *circular,
                };
                for row in 0..*batch {
                    let start = indices.map_or(0, |view| {
                        // SAFETY: the validated INT64 vector has one entry per batch row.
                        unsafe { view.data_ptr::<i64>().add(row).read_unaligned() }
                    });
                    let start = bounds.start(row, start)?;
                    for group in row * prefix..(row + 1) * prefix {
                        for step in 0..*sequence {
                            let position = (start + step) % capacity;
                            let source = (group * sequence + step) * inner;
                            let destination = (group * capacity + position) * inner;
                            for offset in 0..*inner {
                                link_update(destination + offset, source + offset);
                            }
                        }
                    }
                }
            }
            Indexing::Cache { .. } => {}
            Indexing::Elements { axis, update_steps } if update_count != 0 => {
                let selected = normalize_indices(
                    indices.ok_or_else(|| failure("missing element indices"))?,
                    data.shape[*axis] as i32,
                )
                .map_err(|err| failure(&err.to_string()))?;
                for (linear, &index) in selected.iter().enumerate().rev() {
                    let mut remaining = linear as i64;
                    let mut target = 0;
                    for (dim, (&src_step, &dst_step)) in
                        update_steps.iter().zip(&self.spec.data_steps).enumerate()
                    {
                        let coord = remaining / src_step;
                        remaining %= src_step;
                        target += (if dim == *axis {
                            i64::from(index)
                        } else {
                            coord
                        }) * dst_step;
                    }
                    link_update(target as usize, linear);
                }
            }
            Indexing::Elements { .. } => {}
            Indexing::Tuples {
                depth,
                count,
                slice_len,
                ..
            } => {
                let indices = indices.ok_or_else(|| failure("missing tuple indices"))?;
                let read = |index| {
                    // SAFETY: indices is a validated dense tensor and each index lies within its tuple.
                    unsafe {
                        if indices.dtype == DataType::Int64 {
                            indices.data_ptr::<i64>().add(index).read_unaligned()
                        } else {
                            i64::from(indices.data_ptr::<i32>().add(index).read_unaligned())
                        }
                    }
                };
                for tuple in (0..*count).rev() {
                    let mut target = 0;
                    for axis in 0..*depth {
                        let raw = read(tuple * depth + axis);
                        let bound = data.shape[axis] as i64;
                        let coord = if raw < 0 { raw + bound } else { raw };
                        if coord < 0 || coord >= bound {
                            return Err(failure(&format!(
                                "index {raw} in tuple {tuple} at axis {axis} is outside [{}, {bound})",
                                -bound
                            )));
                        }
                        target += coord * self.spec.data_steps[axis];
                    }
                    for offset in 0..*slice_len {
                        let linear = tuple * slice_len + offset;
                        link_update(target as usize + offset, linear);
                    }
                }
            }
        }
        if count == 0 {
            return Ok(());
        }
        let mut graph = self
            .graph
            .lock()
            .map_err(|_| failure("graph cache lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match graph.as_ref() {
            Some((cached, dtype, graph))
                if *cached == [count, update_count] && *dtype == data.dtype =>
            {
                graph
            }
            _ => {
                let lanes = packed.unwrap_or(1);
                let shape = [1, 1, 1, count / lanes];
                let updates = [1, 1, 1, (update_count / lanes).max(1)];
                let source = if let Some(n) = packed {
                    packed_overwrite(n)
                } else {
                    scatter_source(self.spec.reduction, data.dtype)?
                };
                let handle = word_shader(
                    &self.backend.builder_api,
                    [
                        (c"data", shape),
                        (c"values", updates),
                        (c"heads", [1, 1, 1, count]),
                        (c"next", [1, 1, 1, update_count.max(1)]),
                    ],
                    shape,
                    &source,
                )?;
                &graph
                    .insert((
                        [count, update_count],
                        data.dtype,
                        DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .2
            }
        };
        let dummy = 0u32;
        let update = if update_count == 0 {
            &dummy
        } else {
            updates.data_ptr::<u32>()
        };
        // SAFETY: all source arrays and the output match the graph's validated shape.
        let status = unsafe {
            graph.handle.run(
                &[
                    data.data_ptr::<u32>().cast(),
                    update.cast(),
                    heads.as_ptr().cast(),
                    next.as_ptr().cast(),
                ],
                &[output.data_ptr_mut::<u32>().cast()],
                &mut error,
            )
        };
        if status != 0 {
            return Err(diagnostic(&format!("execute {}", self.spec.name), &error));
        }
        Ok(())
    }
}

// One thread owns the entire destination word. Indices may differ even
// between adjacent half values. Copy raw bits so NaNs and signed zeros survive.
fn packed_overwrite(lanes: i32) -> String {
    let bits = 32 / lanes;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 result = args.data.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {{
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) break;
    uint value = ucl::Reinterpret<int, uint>(result[lane]);
    for (int part = 0; part < {lanes}; ++part) {{
      int dst = word * {lanes} + part;
      int index = args.heads.Read(0, 0, dst / 4)[dst % 4];
      while (index >= 0) {{
        int src = index / {lanes};
        uint update = ucl::Reinterpret<int, uint>(args.values.Read(0, 0, src / 4)[src % 4]);
        uint mask = (1u << {bits}) - 1u;
        uint payload = (update >> ((index % {lanes}) * {bits})) & mask;
        value = (value & ~(mask << (part * {bits}))) | (payload << (part * {bits}));
        index = args.next.Read(0, 0, index / 4)[index % 4];
      }}
    }}
    result[lane] = ucl::Reinterpret<uint, int>(value);
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
    )
}

fn scatter_word_width(reduction: ScatterReduction, dtype: DataType) -> Option<i32> {
    match (reduction, dtype) {
        (ScatterReduction::None, _) => words_per_element(dtype),
        (ScatterReduction::Mean, _) => None,
        (ScatterReduction::Add, DataType::Int64) => Some(2),
        (_, DataType::Float32) => Some(1),
        _ => None,
    }
}

fn scatter_source(reduction: ScatterReduction, dtype: DataType) -> Result<String> {
    if reduction == ScatterReduction::Add && dtype == DataType::Int64 {
        return Ok(ADD_INT64.to_owned());
    }
    let mut source = START.to_owned();
    match reduction {
        ScatterReduction::None => source.push_str("        bits = update;\n"),
        ScatterReduction::Add | ScatterReduction::Mul => {
            let arithmetic = if reduction == ScatterReduction::Add {
                '+'
            } else {
                '*'
            };
            source.push_str(&format!(
                "        float value = ucl::Reinterpret<int, float>(bits) {arithmetic} ucl::Reinterpret<int, float>(update);\n        bits = ucl::Reinterpret<float, int>(value);\n"
            ));
        }
        ScatterReduction::Max | ScatterReduction::Min => {
            source.push_str(&compare_update(reduction));
        }
        ScatterReduction::Mean => {
            return Err(EpError::KernelFailed(
                "ML Drift scatter does not support mean reduction".into(),
            ));
        }
    }
    source.push_str(END);
    Ok(source)
}

// Drift word buffers carry INT64 as adjacent low/high 32-bit lanes. Follow
// the low lane's update chain and propagate carry without converting to float.
const ADD_INT64: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 result = args.data.Read(0, 0, slice);
  int4 starts = args.heads.Read(0, 0, slice);
  for (int lane = 0; lane < 4; lane += 2) {
    if (slice * 4 + lane >= args.output.Channels()) break;
    int index = starts[lane];
    uint low = ucl::Reinterpret<int, uint>(result[lane]);
    uint high = ucl::Reinterpret<int, uint>(result[lane + 1]);
    while (index >= 0) {
      int position = index % 4;
      int4 update = args.values.Read(0, 0, index / 4);
      uint sum = low + ucl::Reinterpret<int, uint>(update[position]);
      uint carry = sum < low ? 1u : 0u;
      high += ucl::Reinterpret<int, uint>(update[position + 1]) + carry;
      low = sum;
      index = args.next.Read(0, 0, index / 4)[position];
    }
    result[lane] = ucl::Reinterpret<uint, int>(low);
    result[lane + 1] = ucl::Reinterpret<uint, int>(high);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const START: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 result = args.data.Read(0, 0, slice);
  int4 starts = args.heads.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {
    if (slice * 4 + lane < args.output.Channels()) {
      int index = starts[lane];
      int bits = result[lane];
      while (index >= 0) {
        int4 packed_lanes = args.values.Read(0, 0, index / 4);
        int update = packed_lanes[index % 4];
"#;

// Compare bit patterns for NaN before using floating point under fast math.
fn compare_update(reduction: ScatterReduction) -> String {
    let comparison = if reduction == ScatterReduction::Max {
        '>'
    } else {
        '<'
    };
    format!("{COMPARE} if (right {comparison} left) {{ bits = update; }}\n        }}\n")
}

const COMPARE: &str = r#"
        uint a = ucl::Reinterpret<int, uint>(bits);
        uint b = ucl::Reinterpret<int, uint>(update);
        if ((a & 0x7fffffffu) > 0x7f800000u || (b & 0x7fffffffu) > 0x7f800000u) {
          bits = 2143289344;
        } else {
          float left = ucl::Reinterpret<int, float>(bits);
          float right = ucl::Reinterpret<int, float>(update);
"#;

const END: &str = r#"
        int4 links = args.next.Read(0, 0, index / 4);
        index = links[index % 4];
      }
      result[lane] = bits;
    }
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const SCATTER_CHECKED: &str = r#"
MAIN_FUNCTION($0) {
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= GRID_X || gy >= GRID_Y) return;
  int slice = (ucl::GetGlobalId<2>() * GRID_Y + gy) * GRID_X + gx;
  if (slice >= args.output.Slices()) return;
  RESULT_TYPE result = args.data.Read(0, 0, slice);
  float4 failed = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; lane += LANE_STEP) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) break;
    int offset = word / WORD_WIDTH;
    int c = offset % DATA_C;
    int x = (offset / DATA_C) % DATA_W;
    int y = (offset / DATA_C / DATA_W) % DATA_H;
    int b = offset / DATA_C / DATA_W / DATA_H;
    if ((SCATTER_AXIS != 0 && b >= INDEX_B) || (SCATTER_AXIS != 1 && y >= INDEX_H) ||
        (SCATTER_AXIS != 2 && x >= INDEX_W) || (SCATTER_AXIS != 3 && c >= INDEX_C)) continue;
    int target = SCATTER_AXIS == 0 ? b : (SCATTER_AXIS == 1 ? y : (SCATTER_AXIS == 2 ? x : c));
    for (int i = 0; i < AXIS_LENGTH; ++i) {
      int index_b = SCATTER_AXIS == 0 ? i : b;
      int index_y = SCATTER_AXIS == 1 ? i : y;
      int index_x = SCATTER_AXIS == 2 ? i : x;
      int index_c = SCATTER_AXIS == 3 ? i : c;
      int element = ((index_b * INDEX_H + index_y) * INDEX_W + index_x) * INDEX_C + index_c;
      READ_INDEX
      if (selected == target) {
        UPDATE_VALUE
      }
    }
  }
  args.output.Write(result, 0, 0, slice);
  WRITE_STATUS
}
"#;

const READ_INT64_UPDATE: &str = r#"
        int packed_word = element * 2;
        int low_lane = packed_word % 4;
        int4 update = args.values.Read(0, 0, packed_word / 4);
"#;

const ADD_INT64_UPDATE: &str = r#"
        uint low = ucl::Reinterpret<int, uint>(result[lane]);
        uint high = ucl::Reinterpret<int, uint>(result[lane + 1]);
        uint sum = low + ucl::Reinterpret<int, uint>(update[low_lane]);
        high += ucl::Reinterpret<int, uint>(update[low_lane + 1]) + (sum < low ? 1u : 0u);
        result[lane] = ucl::Reinterpret<uint, int>(sum);
        result[lane + 1] = ucl::Reinterpret<uint, int>(high);
"#;

#[test]
fn symbolic_scatter_nd_checks_tuple_geometry_and_revision() {
    use nxrt_ir::{Attribute, Dim, Graph, NodeId, ValueId};
    let mut graph = Graph::new();
    let rows = Dim::Symbolic(graph.intern_symbol("rows"));
    let mut node = Node::new(
        NodeId(0),
        "ScatterND",
        vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
        vec![ValueId(3)],
    );
    let mut shapes = [
        vec![rows, Dim::Static(4)],
        vec![Dim::Static(2), Dim::Static(1)],
        vec![Dim::Static(2), Dim::Static(4)],
    ];
    let types = [DataType::Float32, DataType::Int32, DataType::Float32];
    assert!(supports_indexed(&node, 29, &shapes, &types));
    assert!(!supports_indexed(&node, 28, &shapes, &types));
    shapes[1][1] = Dim::Static(2);
    assert!(!supports_indexed(&node, 29, &shapes, &types));
    shapes[1][1] = Dim::Symbolic(graph.intern_symbol("depth"));
    assert!(supports_indexed(&node, 29, &shapes, &types));
    shapes[2][1] = Dim::Static(3);
    assert!(!supports_indexed(&node, 29, &shapes, &types));
    shapes[2][1] = Dim::Static(4);
    node.attributes.insert("axis".into(), Attribute::Int(0));
    assert!(!supports_indexed(&node, 29, &shapes, &types));
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_scatter_packed_lanes_preserve_untouched_bits() -> anyhow::Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{DeviceId, NodeId, ValueId};
    let (_, backend) = crate::selected_backend(None).map_err(anyhow::Error::msg)?;
    let backend = Arc::new(backend);
    let n = Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
        vec![ValueId(3)],
    );
    for dtype in [
        DataType::Float16,
        DataType::BFloat16,
        DataType::Float8E4M3FN,
    ] {
        let spec = Scatter::parse(&n, 29, &[vec![8], vec![4], vec![4]]).unwrap();
        let kernel = spec.kernel(backend.clone());
        let past = [0x8000_7e01u32, 0x7fc0_ffff, 0x8000_0080, 0x7f01_1234];
        let updates = [0x4321_8000u32, 0x7e01_ffff];
        let mut out = [0u32; 4];
        let indices = [-1i64, 0, 2, 5];
        let view = |ptr, t, shape| TensorView::new(DevicePtr(ptr), t, shape, &[1], DeviceId::cpu());
        kernel.execute(
            &[
                view(past.as_ptr().cast(), dtype, &[8]),
                view(indices.as_ptr().cast(), DataType::Int64, &[4]),
                view(updates.as_ptr().cast(), dtype, &[4]),
            ],
            &mut [TensorMut::new(
                DevicePtrMut(out.as_mut_ptr().cast()),
                dtype,
                &[8],
                &[1],
                DeviceId::cpu(),
            )],
        )?;
        let width = if dtype == DataType::Float8E4M3FN {
            1
        } else {
            2
        };
        let mut expected = past
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let bytes = updates
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        for (i, pos) in indices.into_iter().enumerate() {
            let dst = pos.rem_euclid(8) as usize * width;
            expected[dst..dst + width].copy_from_slice(&bytes[i * width..i * width + width]);
        }
        assert_eq!(
            out.into_iter()
                .flat_map(u32::to_le_bytes)
                .take(8 * width)
                .collect::<Vec<_>>(),
            expected[..8 * width]
        );
    }
    Ok(())
}
