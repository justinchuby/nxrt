//! In-process specialization for batch-one FP32 graphs with explicit FP16 compute.
//! Logical shapes stay in IR. Long signals can retain dense frame tiles through layout-preserving operations.
use super::{error, lower};
use ane::{DataType::Float32, Graph as Builder, Tensor};
use half::f16;
use nxrt_ep_api::provider::PartitionWeights;
use nxrt_ir::{DataType, Graph, Node, ValueId, WeightRef};
use std::collections::{HashMap, HashSet};

mod experts;
mod mask;
#[derive(Clone)]
pub(super) enum Transform {
    Fourier(Fourier),
    Truncate,
    IntegerRatio(f32),
    PrefixRows(mask::PrefixRows, usize),
    Coordinates(fourier::Coordinates),
    Indices(usize),
    Embedding {
        dtype: DataType,
        table: usize,
        rows: usize,
        width: usize,
    },
    RowSelector {
        target: Option<i64>,
        last: bool,
    },
    Mask(mask::Visibility),
    Offsets(mask::Offsets),
}
mod fourier;
pub(super) use fourier::Fourier;
mod linear_attention;
mod movement;
mod projection;
mod range;
mod regions;
mod routing;
mod vision;
pub(super) use range::GroupNorm;
use regions::Region;
pub(super) use vision::stabilize_norm;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum RowNorm {
    #[default]
    Native,
    Short,
    Extended,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Normalization {
    pub(super) group: GroupNorm,
    pub(super) stabilize_rms: bool,
    pub(super) row_norm: RowNorm,
    pub(super) stabilize_attention: bool,
}

#[cfg(test)]
mod tests;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) fn dims(g: &Graph, id: ValueId) -> nxrt_ep_api::Result<Vec<usize>> {
    let shape = g
        .value(id)
        .tensor_shape()
        .ok_or_else(|| error(format!("missing shape for {id:?}; run shape inference")))?;
    let shape = shape.iter().enumerate().map(|(i,d)| {
        d.as_static()
            .or((i==0).then_some(1))
            .filter(|&n|n>0&&n<=i32::MAX as usize)
            .ok_or_else(|| {
                error(format!("expected positive static extent at {id:?} axis {i}; only leading batch may be symbolic"))
            })
    }).collect::<nxrt_ep_api::Result<Vec<_>>>()?;
    if nxrt_ir::checked_numel(&shape).is_none_or(|n| n > isize::MAX as usize / 4) {
        return Err(error(format!(
            "FP32 shape {shape:?} exceeds addressable storage"
        )));
    }
    Ok(shape)
}
fn input(n: &Node, i: usize) -> Result<ValueId> {
    n.inputs()
        .get(i)
        .copied()
        .flatten()
        .ok_or_else(|| format!("{} requires input {i}", n.op_type).into())
}
fn producer<'a>(g: &'a Graph, id: ValueId, op: &str) -> Result<&'a Node> {
    let n = g
        .value(id)
        .producer()
        .map(|i| g.node(i))
        .filter(|n| n.op_type == op && n.domain().is_empty())
        .ok_or_else(|| format!("expected standard {op} producing {id:?}"))?;
    Ok(n)
}
// Callback payloads are separate from owned IR. No borrowed address can
// enter an initializer, a retained graph or a compiled kernel.
struct Source<'a> {
    graph: &'a Graph,
    // Original ABI order, including certified initializer slots removed from graph.inputs().
    ports: &'a [ValueId],
    weights: Option<&'a PartitionWeights<'a>>,
    // Admission validates immutable payloads but does not compile the plan.
    materialize: bool,
}
impl std::ops::Deref for Source<'_> {
    type Target = Graph;
    fn deref(&self) -> &Graph {
        self.graph
    }
}
impl<'a> From<&'a Graph> for Source<'a> {
    fn from(graph: &'a Graph) -> Self {
        Self {
            graph,
            ports: graph.inputs(),
            weights: None,
            materialize: true,
        }
    }
}
struct Constant<'a> {
    dims: Vec<usize>,
    data: &'a [u8],
}
fn constant<'a>(g: &'a Source<'_>, id: ValueId, dtype: DataType) -> Result<Constant<'a>> {
    let shape = dims(g, id)?;
    if g.is_constant_initializer(id) && g.value(id).dtype() == dtype {
        let bytes = match g.initializer(id) {
            Some(WeightRef::Inline(w)) if w.dtype == dtype && w.dims == shape => Some(&w.data[..]),
            Some(
                WeightRef::External {
                    dtype: dt, dims, ..
                }
                | WeightRef::Unresolved { dtype: dt, dims },
            ) if *dt == dtype && *dims == shape => g.weights.and_then(|ws| ws.get(&id).copied()),
            _ => None,
        };
        if let Some(data) = bytes
            && nxrt_ir::checked_expected_bytes(dtype, &shape) == Some(data.len())
        {
            return Ok(Constant { dims: shape, data });
        }
    }
    Err(
        format!("resolve {id:?} to an immutable {dtype:?} initializer with matching dimensions")
            .into(),
    )
}
// For nonnegative padding, any positive input extent gives the same
// increase. Widths not available at discovery are handled conservatively.
pub(super) fn probe_padding(
    g: &Graph,
    n: &Node,
    rank: usize,
) -> Option<Vec<nxrt_ir::pad::PackedAxis>> {
    let spec = nxrt_ir::pad::Parameters::parse(n, g.effective_opset(n)?).ok()?;
    movement::padding_plan(&Source::from(g), n, &spec, &vec![1; rank]).ok()
}

fn ints(g: &Source, id: ValueId) -> Result<Vec<i64>> {
    let w = constant(g, id, DataType::Int64)?;
    if w.dims.len() > 1 || w.data.len() > 10 * 8 {
        return Err("expected scalar or short INT64 metadata for rank <=5".into());
    }
    Ok(w.data
        .chunks_exact(8)
        .map(|x| i64::from_le_bytes(x.try_into().unwrap()))
        .collect())
}
fn floats<'a>(g: &'a Source<'_>, id: ValueId) -> Result<&'a [f32]> {
    let w = constant(g, id, DataType::Float32)?;
    bytemuck::try_cast_slice(w.data).map_err(|_| "expected aligned FP32 data".into())
}
fn scalar_float(g: &Source, id: ValueId) -> Result<f32> {
    if !dims(g, id)?.is_empty() {
        return Err(format!("expected an immutable FP32 scalar at {id:?}").into());
    }
    Ok(floats(g, id)?[0])
}
fn reduced(dtype: DataType) -> bool {
    matches!(dtype, DataType::Float16 | DataType::BFloat16)
}
fn terminal(g: &Graph, id: ValueId) -> bool {
    if g.value(id).is_graph_output() {
        return g.uses(id).is_empty();
    }
    // A final widening Cast preserves the dense layout and logical axes.
    reduced(g.value(id).dtype())
        && private_fp32_consumers(g, id)
        && g.uses(id).iter().all(|&(user, _)| {
            let n = g.node(user);
            n.is_default_domain()
                && n.output_values().all(|out| {
                    g.value(out).is_graph_output()
                        && g.uses(out).is_empty()
                        && g.value(out).shape() == g.value(id).shape()
                })
        })
}

// A leading singleton leaves flat order and trailing broadcast
// axes unchanged. Only omit it on private edges with rank-independent math
// or operations that explicitly remap the logical axes below.
fn implicit_batch(g: &Graph, id: ValueId, shape: &[usize]) -> bool {
    // Feed shapes stay logical at the ABI. Only expose their trailing
    // axes to operations that explicitly remap the batch dimension.
    let feed = g.value(id).producer().is_none();
    matches!(shape, [1, _, _, _, _])
        && !g.value(id).is_graph_output()
        && (!feed || (g.inputs().contains(&id) && !g.is_constant_initializer(id)))
        && g.uses(id)
            .iter()
            .all(|&(user, slot)| match g.node(user).op_type.as_str() {
                "Reshape" | "Split" | "Expand" | "ReduceMean" => !feed && slot == 0,
                "Conv" => slot == 0 && producer(g, id, "Split").is_ok(),
                "Transpose" => {
                    slot == 0
                        && g.node(user)
                            .output_values()
                            .all(|y| !g.value(y).is_graph_output())
                }
                "Concat" => true,
                "Add" | "Mul" | "Sub" | "Div" | "MatMul" => !feed,
                _ => false,
            })
}

// Combine leading batch axes and stack frames along height. These are
// contiguous views only. The runtime still checks the full logical shape.
fn dense_video_shape(shape: &[usize]) -> Option<[usize; 4]> {
    let [batch @ .., channels, d, h, w] = shape else {
        return None;
    };
    let extent = |axes: &[usize]| nxrt_ir::checked_numel(axes).filter(|&v| v <= i32::MAX as usize);
    Some([extent(batch)?, *channels, extent(&[*d, *h])?, *w])
}

// Keep logical axes for permutation checks and ABI metadata. Only merge
// axes across dense views or consumers that understand the packed layout.
fn surface_shape(g: &Graph, id: ValueId, logical: Vec<usize>) -> Vec<usize> {
    if logical.len() == 3 && producer(g, id, "Cast").is_ok() {
        return lower::constant_shape(g, id, logical);
    }
    if logical.len() >= 5
        && let Some(producer) = g.value(id).producer()
        && let Some(shape) = dense_video_shape(&logical)
    {
        let rank_five = logical.len() == 5;
        let private_view = |other: &str| {
            rank_five
                && !g.value(id).is_graph_output()
                && g.uses(id).iter().all(|&(user, slot)| {
                    let kind = g.node(user).op_type.as_str();
                    slot == 0 && (kind == "Slice" || kind == other)
                })
        };
        let dense = match g.node(producer).op_type.as_str() {
            "Pad" => private_view("Reshape"),
            "Reshape" => private_view("Conv") || (!rank_five && terminal(g, id)),
            "Slice" => rank_five && terminal(g, id),
            _ => false,
        };
        if dense {
            return shape.to_vec();
        }
    }
    if implicit_batch(g, id, &logical) {
        return logical[1..].to_vec();
    }
    if logical.len() == 5
        && let Some(producer) = g.value(id).producer()
        && matches!(
            g.node(producer).op_type.as_str(),
            "Transpose" | "Reshape" | "Cast"
        )
        && (terminal(g, id)
            || g.uses(id).into_iter().all(|(user, slot)| {
                let n = g.node(user);
                slot == 0
                    && n.op_type == "Transpose"
                    && n.output_values().all(|out| terminal(g, out))
            }))
        && let Some(shape) = dense_video_shape(&logical)
    {
        return shape.to_vec();
    }
    logical
}
fn squeeze(b: &Builder, x: &Tensor, axes: &[i64], target: &[usize]) -> Result<Tensor> {
    // Restoring just the removed singleton axes must recover the input.
    if nxrt_ir::shape_transform::unsqueeze(target, axes, 1)? != x.shape() {
        return Err(format!("Squeeze axes {axes:?} cannot remove singleton dimensions from {:?} to produce {target:?}", x.shape()).into());
    }
    reshape(b, x, target)
}

fn reshape(b: &Builder, x: &Tensor, dims: &[usize]) -> Result<Tensor> {
    Ok(match *dims {
        [a] => b.reshape(x, [a])?,
        [a, c] => b.reshape(x, [a, c])?,
        [a, c, d] => b.reshape(x, [a, c, d])?,
        [a, c, d, e] => b.reshape(x, [a, c, d, e])?,
        _ => {
            return Err(
                format!("cannot represent {dims:?} as an ANE tensor; use rank 1..4").into(),
            );
        }
    })
}
// Collect directly into the immutable allocation retained by the MIL graph.
// Cap consumption even when a view supplies an iterator without an exact size.
fn packed_bytes(dims: &[usize], data: impl Iterator<Item = f32>) -> Result<std::sync::Arc<[u8]>> {
    let elements = nxrt_ir::checked_numel(dims).ok_or("ANE weight size overflow")?;
    let len = elements
        .checked_mul(2)
        .filter(|&n| n <= isize::MAX as usize / 2)
        .ok_or("ANE weight byte size overflow")?;
    let (min, max) = data.size_hint();
    if min > elements || max.is_some_and(|n| n < elements) {
        return Err(format!("weight {dims:?} requires {elements} elements").into());
    }
    let mut allocation = std::sync::Arc::<[u8]>::new_uninit_slice(len);
    let dst = std::sync::Arc::get_mut(&mut allocation).expect("fresh weight allocation");
    let mut it = data;
    let mut written = 0;
    for (lane, value) in dst.as_chunks_mut::<2>().0.iter_mut().zip(&mut it) {
        let [lo, hi] = f16::from_f32(value).to_le_bytes();
        lane[0].write(lo);
        lane[1].write(hi);
        written += 1;
    }
    if written != elements || it.next().is_some() {
        return Err(format!("weight {dims:?} requires {elements} elements").into());
    }
    // SAFETY: every two-byte lane was initialized and len is exactly 2 * elements.
    let bytes = unsafe { allocation.assume_init() };
    if !projection::finite_fp16(&bytes) {
        return Err(format!("weight {dims:?} outside finite FP16 range").into());
    }
    Ok(bytes)
}
fn embed(b: &Builder, dims: &[usize], data: impl Iterator<Item = f32>) -> Result<Tensor> {
    Ok(lower::shared_source(
        b,
        if dims.is_empty() { &[1] } else { dims },
        Some(packed_bytes(dims, data)?),
    )?)
}
fn scalar(b: &Builder, x: f32) -> Result<Tensor> {
    embed(b, &[1], std::iter::once(x))
}
fn project(
    b: &Builder,
    x: &Tensor,
    w: &[f32],
    width: usize,
    start: usize,
    end: usize,
) -> Result<Tensor> {
    let k = *x
        .shape()
        .last()
        .ok_or("projection requires a channel axis")?;
    if k.checked_mul(width) != Some(w.len()) || end > width || start >= end {
        return Err("projection does not match matrix dimensions".into());
    }
    let weights = embed(
        b,
        &[end - start, k],
        (start..end).flat_map(|j| (0..k).map(move |i| w[i * width + j])),
    )?;
    Ok(b.linear(x, &weights, None)?)
}

fn logistic(b: &Builder, x: &Tensor) -> Result<Tensor> {
    // The direct ANE sigmoid loses accuracy through repeated gated blocks.
    // Use sigmoid(x) = 0.5 + 0.5*tanh(0.5*x) in reduced precision.
    Ok(b.addition(&b.scaled_tanh(x, 0.5, 0.5)?, &scalar(b, 0.5)?)?)
}
// Keep the flattened time dimension internal. Arbitrary operators must not
// observe a different rank, reduction axis, or broadcasting convention.
fn time_layout(
    g: &Source,
    n: &Node,
    region: Option<&Region>,
    tiled: &HashMap<ValueId, [usize; 2]>,
) -> Result<bool> {
    if let Some(r) = region {
        if r.sources().iter().any(|v| tiled.contains_key(v)) {
            return Err("region cannot consume a tiled time axis".into());
        }
        return Ok(matches!(r, Region::OverlapAdd(_)));
    }
    let Some(tile) = n.input_values().find_map(|v| tiled.get(&v)) else {
        return Ok(false);
    };
    let pointwise = matches!(
        n.op_type.as_str(),
        "Add" | "Sub" | "Div" | "Mul" | "Identity"
    );
    let concat =
        n.op_type == "Concat" && matches!(n.attr("axis").and_then(|a| a.as_int()), Some(0 | 1));
    if !concat && !pointwise {
        return Err("expected pointwise arithmetic or batch/channel concatenation".into());
    }
    for v in n.input_values() {
        match tiled.get(&v) {
            Some(t) if t == tile => {}
            None if pointwise && dims(g, v)?.is_empty() => {}
            _ => return Err("expected matching time tiles or scalar arithmetic operands".into()),
        }
    }
    Ok(true)
}

fn tiled_time(logical: &[usize], physical: &[usize]) -> bool {
    matches!((logical,physical),([b,c,n],[a,d,h,w]) if b==a && c==d && h.checked_mul(*w)==Some(*n))
}
struct Compiler<'a> {
    policy: Normalization,
    range: range::RangePlan,
    g: &'a Source<'a>,
    b: Builder,
    values: HashMap<ValueId, Tensor>,
    filters: HashMap<ValueId, projection::FilterView>,
}
impl Compiler<'_> {
    fn value(&mut self, id: ValueId) -> Result<Tensor> {
        if let Some(&v) = self.values.get(&id) {
            return Ok(v);
        }
        let shape = lower::constant_shape(self.g, id, dims(self.g, id)?);
        let v = if self.range.weights.contains(&id) {
            projection::scaled_constant(self.g, &self.b, id, &shape)?
        } else if reduced(self.g.value(id).dtype()) {
            projection::projection_constant(self.g, &self.b, id, &shape, false)?
        } else if self.g.value(id).dtype() == DataType::Bool {
            embed(
                &self.b,
                &shape,
                constant(self.g, id, DataType::Bool)?
                    .data
                    .iter()
                    .map(|&v| f32::from(v != 0)),
            )?
        } else {
            embed(
                &self.b,
                &shape,
                constant(self.g, id, DataType::Float32)?
                    .data
                    .chunks_exact(4)
                    .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())),
            )?
        };
        self.values.insert(id, v);
        Ok(v)
    }
    fn node(&mut self, n: &Node, out: ValueId) -> Result<Tensor> {
        let g = self.g;
        let id = input(n, 0)?;
        if n.op_type == "CastLike"
            && n.inputs().len() == 2
            && n.attributes.is_empty()
            && g.value(input(n, 1)?).dtype() == DataType::Float32
            && g.value(out).dtype() == DataType::Float32
        {
            if g.value(id).dtype() == DataType::Float32 {
                return self.value(id);
            }
            if matches!(g.value(id).dtype(), DataType::BFloat16 | DataType::Float16) {
                return projection::projection_constant(g, &self.b, id, &dims(g, id)?, false);
            }
        }
        if n.op_type == "Cast" && projection::widened_weight(g, out).is_some() {
            if self.range.weights.contains(&out) {
                return projection::scaled_constant(g, &self.b, out, &dims(g, out)?);
            }
            return projection::projection_constant(
                g,
                &self.b,
                out,
                &surface_shape(g, out, dims(g, out)?),
                false,
            );
        }
        if (n.op_type == "Attention" && n.inputs().len() == 3)
            || (reduced_binary(n) && reduced(g.value(out).dtype()))
        {
            let dtype = g.value(out).dtype();

            for v in n.input_values() {
                if g.value(v).dtype() != dtype {
                    return Err(format!(
                        "{} requires matching operand and output types",
                        n.op_type
                    )
                    .into());
                }
            }
        }
        if n.op_type == "Gather"
            && n.inputs().len() == 2
            && n.attributes.keys().all(|k| k == "axis")
            && !dims(g, input(n, 1)?)?.is_empty()
        {
            if let Some(&indices) = self.values.get(&input(n, 1)?)
                && indices.data_type() == ane::DataType::UInt16
            {
                return movement::embedding(g, &self.b, id, indices);
            }
            if let Some(axis) = movement::reverse_axis(g, n)? {
                let x = self.value(id)?;
                if x.shape() != dims(g, id)? {
                    return Err("reverse Gather requires untiled input".into());
                }
                return Ok(self.b.reverse(&x, &[axis as i64])?);
            }
            if !g.is_constant_initializer(id) {
                let x = self.value(id)?;
                return movement::gather_runs(g, &self.b, n, x);
            }
            return movement::gather(g, &self.b, n, &dims(g, out)?);
        }
        if let Some(view) = self.filters.get(&out) {
            return view.bind(g, &self.b, out);
        }
        // Only data operands of promoted selections may be converted.
        // Shape metadata, Gather indices and comparison operands stay INT64.
        if g.value(out).dtype() == DataType::Int64
            && matches!(n.op_type.as_str(), "Where" | "Concat")
        {
            for v in n.input_values().skip(usize::from(n.op_type == "Where")) {
                if g.is_constant_initializer(v) && !self.values.contains_key(&v) {
                    let data = constant(g, v, DataType::Int64)?;
                    self.values.insert(
                        v,
                        embed(
                            &self.b,
                            &data.dims,
                            data.data
                                .chunks_exact(8)
                                .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as f32),
                        )?,
                    );
                }
            }
        }
        let x = self.value(id)?;
        let b = &self.b;
        let target = dims(g, out)?;
        let param = |i| ints(g, input(n, i)?);
        let op = n.op_type.as_str();
        if op == "Pad" && target.len() == 5 {
            return movement::video_pad(g, b, n, &x);
        }
        if implicit_batch(g, out, &target) {
            match op {
                "Unsqueeze" if unsqueezed_source(g, out) == Some(id) => {
                    return reshape(b, &x, &target[1..]);
                }
                "Transpose" if n.inputs().len() == 1 && n.attributes.len() == 1 => {
                    let Some([0, axes @ ..]) = n.attr("perm").and_then(|v| v.as_ints()) else {
                        return Err("Transpose must preserve implicit batch".into());
                    };
                    let perm = axes
                        .iter()
                        .map(|&v| usize::try_from(v).ok().and_then(|a| a.checked_sub(1)))
                        .collect::<Option<Vec<_>>>()
                        .ok_or("invalid implicit batch permutation")?;
                    if !implicit_batch(g, id, &dims(g, id)?)
                        || perm.len() != 4
                        || !(0..4).all(|i| perm.contains(&i))
                    {
                        return Err("expected a private rank-five transpose".into());
                    }
                    return Ok(b.transpose(&x, perm)?);
                }
                "Concat" if n.attributes.len() == 1 && n.attr("axis").is_some() => {
                    let axis = movement::axis(n, 5)?
                        .checked_sub(1)
                        .ok_or("cannot concatenate implicit batches")?;
                    let args = n
                        .input_values()
                        .map(|v| {
                            if !implicit_batch(g, v, &dims(g, v)?) {
                                return Err("expected rank-five Concat inputs".into());
                            }
                            self.value(v)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    return Ok(self
                        .b
                        .concat(&args.iter().collect::<Vec<_>>(), axis, false)?);
                }
                "Reshape" | "Expand" | "Add" | "Sub" | "Div" | "Mul" | "MatMul" => {}
                _ => return Err("unsupported implicit batch operator".into()),
            }
        }
        match op {
            "GatherND" | "ScatterND" if g.is_constant_initializer(input(n, 1)?) => {
                let updates = if op == "ScatterND" {
                    Some(self.value(input(n, 2)?)?)
                } else {
                    None
                };
                movement::constant_rows(g, &self.b, n, &x, updates.as_ref())
            }
            "GatherND"
                if n.inputs().len() == 2
                    && n.attributes.len() == 1
                    && n.attr("batch_dims").and_then(|a| a.as_int()) == Some(1) =>
            {
                let index = input(n, 1)?;
                let [batch, seq, width] = dims(g, id)?[..] else {
                    return Err("batched GatherND requires a rank-three table".into());
                };
                let selector = producer(g, index, "ArgMax")?;
                if dims(g, input(selector, 0)?)? != [batch, seq]
                    || x.shape() != [batch, seq, width]
                    || g.value(id).dtype() != DataType::Float32
                {
                    return Err("GatherND rows disagree with ArgMax coordinates".into());
                }
                let indices = self.value(index)?;
                if indices.data_type() != ane::DataType::UInt16 || indices.shape() != [batch] {
                    return Err("GatherND expects one packed ArgMax index per batch".into());
                }
                let flat = self.b.reshape(&x, [batch * seq, width])?;
                movement::selected_rows(&self.b, &flat, &indices)
            }
            "Less" | "Greater" | "LessOrEqual" | "GreaterOrEqual"
                if private_comparison(g, n, out) =>
            {
                let y = self.value(input(n, 1)?)?;
                // Keep the two canonical MIL comparisons. With a constant RHS,
                // native Greater and LessEqual can select the wrong branch at a tie.
                Ok(match op {
                    "Less" => self.b.less_than(&x, &y)?,
                    "Greater" => self.b.less_than(&y, &x)?,
                    "LessOrEqual" => self.b.greater_than_or_equal_to(&y, &x)?,
                    _ => self.b.greater_than_or_equal_to(&x, &y)?,
                })
            }
            "And" | "Or"
                if n.attributes.is_empty()
                    && n.inputs().len() == 2
                    && g.value(out).dtype() == DataType::Bool
                    && n.input_values()
                        .all(|v| g.value(v).dtype() == DataType::Bool) =>
            {
                // All visibility inputs are canonical zero or one, including
                // immutable predicates folded before device specialization.
                let rhs = self.value(input(n, 1)?)?;
                let numeric = |t: Tensor| -> Result<Tensor> {
                    if t.data_type() == ane::DataType::Bool {
                        Ok(self
                            .b
                            .select(&t, &scalar(&self.b, 1.)?, &scalar(&self.b, 0.)?)?)
                    } else {
                        Ok(t)
                    }
                };
                let x = numeric(x)?;
                let rhs = numeric(rhs)?;
                if op == "Or" {
                    Ok(self.b.maximum(&x, &rhs)?)
                } else {
                    Ok(self.b.multiplication(&x, &rhs)?)
                }
            }
            "Where"
                if n.attributes.is_empty()
                    && n.inputs().len() == 3
                    && g.value(id).dtype() == DataType::Bool
                    && matches!(g.value(out).dtype(), DataType::Int64 | DataType::Float32)
                    && n.input_values()
                        .skip(1)
                        .all(|v| g.value(v).dtype() == g.value(out).dtype()) =>
            {
                let mut branch = |slot| -> Result<Tensor> {
                    let v = input(n, slot)?;
                    // A literal -inf is exactly representable in FP16. Keep
                    // finite sentinels on their distinct masked-softmax path.
                    if scalar_float(g, v).ok() == Some(f32::NEG_INFINITY) {
                        Ok(self.b.constant(&[f32::NEG_INFINITY], [1])?)
                    } else {
                        self.value(v)
                    }
                };
                let yes = branch(1)?;
                let no = branch(2)?;
                let condition = if x.data_type() == ane::DataType::Bool {
                    x
                } else {
                    self.b.greater_than(&x, &scalar(&self.b, 0.)?)?
                };
                Ok(self.b.select(&condition, &yes, &no)?)
            }
            "Resize" => vision::resize(g, b, n, &x, &target),
            "Cast" if casts_to(n, DataType::Bool) && g.value(id).dtype() == DataType::Int64 => {
                // Every nonzero integer has magnitude >= 1 after narrowing.
                // Normalize both signs before predicate or numeric consumers.
                let zero = scalar(b, 0.)?;
                Ok(b.select(&b.not_equal(&x, &zero)?, &scalar(b, 1.)?, &zero)?)
            }
            "Cast" if casts_to_fp32(n) && x.data_type() == ane::DataType::Bool => {
                Ok(b.select(&x, &scalar(b, 1.)?, &scalar(b, 0.)?)?)
            }
            "Cast" if projection::bf16_round_trip(g, n, out) => projection::round_bf16(b, &x),
            "Cast" if casts_to(n, g.value(out).dtype()) => Ok(x),
            "Identity" if n.inputs().len() == 1 && n.attributes.is_empty() => Ok(x),
            "InstanceNormalization" if x.shape() == dims(g, id)? => {
                vision::instance_norm(g, b, n, &x, self.policy.row_norm)
            }
            "BatchNormalization" => vision::batch_norm(g, b, n, &x),
            "Sin" if n.inputs().len() == 1 && n.attributes.is_empty() => Ok(b.sin(&x)?),
            "Cos" if n.inputs().len() == 1 && n.attributes.is_empty() => Ok(b.cos(&x)?),
            "Clip" if n.inputs().len() <= 3 && n.attributes.is_empty() => {
                let bound = |id| -> Result<f32> {
                    let value = scalar_float(g, id)?;
                    if !f16::from_f32(value).is_finite()
                        || (value != 0. && f16::from_f32(value) == f16::ZERO)
                    {
                        return Err("Clip bounds must fit finite FP16".into());
                    }
                    Ok(value)
                };
                let optional =
                    |i: usize| n.inputs().get(i).copied().flatten().map(bound).transpose();
                let (min, max) = match (optional(1)?, optional(2)?) {
                    (None, None) => return Ok(x),
                    (Some(min), None) => return Ok(b.maximum(&x, &scalar(b, min)?)?),
                    (None, Some(max)) => return Ok(b.minimum(&x, &scalar(b, max)?)?),
                    (Some(min), Some(max)) => (min, max),
                };
                if min >= max {
                    return Err("ANE Clip requires a lower bound below its upper bound".into());
                }
                if min == 0. && max == 6. {
                    Ok(b.relu6(&x)?)
                } else {
                    Ok(b.clamp(&x, min, max)?)
                }
            }
            // Without a training input, modern single-output Dropout
            // preserves its activation. Conversion may supply a scalar ratio.
            "Dropout"
                if g.effective_opset(n).is_some_and(|v| v >= 12)
                    && n.attributes.is_empty()
                    && n.inputs().len() <= 2 =>
            {
                if n.inputs().len() == 2 && !(0.0..1.).contains(&scalar_float(g, input(n, 1)?)?) {
                    return Err("expected an inference Dropout ratio in [0, 1)".into());
                }
                Ok(x)
            }
            "Dropout"
                if n.inputs().len() == 1
                    && n.attributes.iter().all(|(k, a)| {
                        k == "ratio" && a.as_float().is_some_and(|r| (0.0..1.).contains(&r))
                    })
                    && g.effective_opset(n).is_some_and(|v| v < 12) =>
            {
                Ok(x)
            }
            "Flatten" if n.inputs().len() == 1 && n.attributes.keys().all(|k| k == "axis") => {
                let rank = x.shape().len();
                let axis = n
                    .attr("axis")
                    .map_or(Some(1), |a| a.as_int())
                    .and_then(|a| {
                        if a == rank as i64 {
                            Some(rank)
                        } else {
                            nxrt_ir::try_resolve_axis(a, rank)
                        }
                    })
                    .ok_or("invalid Flatten axis")?;
                let (prefix, suffix) = x.shape().split_at(axis);
                reshape(b, &x, &[prefix.iter().product(), suffix.iter().product()])
            }
            "Gemm" => projection::gemm(g, b, n, &x, out, self.range.projection_scale(out)),
            "RMSNormalization"
                if n.inputs().len() == 2 && g.effective_opset(n).is_some_and(|v| v >= 23) =>
            {
                let scale = input(n, 1)?;
                let width = *x
                    .shape()
                    .last()
                    .ok_or("RMSNormalization needs a feature axis")?;
                let shape = dims(g, scale)?;
                let dtype = g.value(id).dtype();
                if !(dtype == DataType::Float32 || reduced(dtype))
                    || g.value(scale).dtype() != dtype
                    || g.value(out).dtype() != dtype
                    || x.shape() != dims(g, id)?
                    || (!shape.is_empty() && shape != [width])
                {
                    return Err("RMSNormalization requires floating activations and a matching scalar or last-axis scale vector".into());
                }
                // Only omit the multiply for an immutable, exact scalar one.
                let identity = shape.is_empty()
                    && constant(g, scale, DataType::Float32)
                        .is_ok_and(|w| w.data == 1f32.to_le_bytes());
                let scale = (!identity).then(|| self.value(scale)).transpose()?;
                projection::rms_norm(&self.b, n, &x, scale.as_ref(), self.policy.stabilize_rms)
            }
            "Conv" | "ConvTranspose"
                if !lower::static_convolution_with(g, n, |v| {
                    g.is_constant_initializer(v)
                        || projection::widened_weight(g, v).is_some()
                        || self.filters.contains_key(&v)
                }) =>
            {
                Err(format!(
                    "{op} requires immutable filters matching input rank and optional constant bias"
                )
                .into())
            }
            "MatMul"
                if n.inputs().len() == 2
                    && n.attributes.is_empty()
                    && g.is_constant_initializer(input(n, 1)?)
                    && dims(g, input(n, 1)?)?.len() == 2 =>
            {
                let w = input(n, 1)?;
                let [k, width] = dims(g, w)?[..] else {
                    return Err("expected a matrix initializer".into());
                };
                if x.shape().last() != Some(&k) || g.value(w).dtype() != DataType::Float32 {
                    return Err("expected an FP32 matrix matching the input channels".into());
                }
                let weights = projection::projection_constant(g, b, w, &[width, k], true)?;
                Ok(b.linear(&x, &weights, None)?)
            }
            "Pad" => movement::pad(g, b, n, &x),
            "Expand" | "Tile" if n.attributes.is_empty() && n.inputs().len() == 2 => {
                let requested = param(1)?
                    .into_iter()
                    .map(usize::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let source = dims(g, id)?;
                let implicit = op == "Expand" && implicit_batch(g, out, &target);
                if requested.contains(&0)
                    || dims(g, input(n, 1)?)? != [requested.len()]
                    || (source != x.shape()
                        && !(implicit
                            && implicit_batch(g, id, &source)
                            && source[1..] == *x.shape())
                        && !(op == "Expand" && source.is_empty() && x.shape() == [1]))
                {
                    return Err(format!(
                        "{op} requires positive static vector metadata and an untiled input"
                    )
                    .into());
                }
                let (x, repeats) = if op == "Expand" {
                    if nxrt_ir::broadcast_shapes(&source, &requested)? != target {
                        return Err("incompatible Expand dimensions".into());
                    }
                    let mut padded = vec![1; target.len() - source.len()];
                    padded.extend_from_slice(&source);
                    let skip = usize::from(implicit);
                    let padded = &padded[skip..];
                    let x = if padded == x.shape() {
                        x
                    } else {
                        reshape(b, &x, padded)?
                    };
                    let repeats = target[skip..]
                        .iter()
                        .zip(padded)
                        .map(|(a, b)| a / b)
                        .collect::<Vec<_>>();
                    (x, repeats)
                } else {
                    if source.len() != requested.len()
                        || !source
                            .iter()
                            .zip(&requested)
                            .map(|(a, b)| a.checked_mul(*b))
                            .eq(target.iter().copied().map(Some))
                    {
                        return Err(
                            "Tile repeats must match the input rank and produce the declared shape"
                                .into(),
                        );
                    }
                    (x, requested)
                };
                if repeats.iter().all(|&n| n == 1) {
                    Ok(x)
                } else {
                    Ok(b.tile(&x, &repeats)?)
                }
            }
            "Gather"
                if n.inputs().len() == 2
                    && n.attributes.keys().all(|k| k == "axis")
                    && dims(g, input(n, 1)?)?.is_empty() =>
            {
                let axis = n
                    .attr("axis")
                    .map_or(Some(0), |a| a.as_int())
                    .and_then(|v| nxrt_ir::try_resolve_axis(v, x.shape().len()))
                    .ok_or("invalid Gather axis")?;
                if let Some(indices) = self.values.get(&input(n, 1)?)
                    && indices.data_type() == ane::DataType::UInt16
                    && axis == 0
                    && x.shape().len() == 2
                    && x.shape() == dims(g, id)?
                {
                    let table = b.transpose(&x, [1, 0])?;
                    return Ok(b.squeeze(&b.gather(&table, indices, 1)?, &[1])?);
                }
                let index = nxrt_ir::try_resolve_axis(param(1)?[0], x.shape()[axis])
                    .ok_or("Gather index out of range")?;
                let mut begin = vec![0; x.shape().len()];
                begin[axis] = index;
                let mut size = x.shape().to_vec();
                size[axis] = 1;
                let slice = b.slice(&x, begin, size)?;
                if x.shape().len() == 1 {
                    Ok(slice)
                } else {
                    Ok(b.squeeze(&slice, &[axis])?)
                }
            }
            "Reshape" => reshape(b, &x, &surface_shape(g, out, target)),
            "Squeeze"
                if n.inputs().len() == 2
                    && n.attributes.is_empty()
                    && g.effective_opset(n).is_some_and(|v| v >= 13) =>
            {
                let axes = param(1)?;
                if dims(g, input(n, 1)?)? != [axes.len()] {
                    return Err("expected Squeeze axis vector".into());
                }
                squeeze(b, &x, &axes, &target)
            }
            "Unsqueeze" => reshape(
                b,
                &x,
                &nxrt_ir::shape_transform::unsqueeze(x.shape(), &param(1)?, 1)?,
            ),
            "Slice" => movement::slice(g, b, n, &x),
            "Sigmoid" if n.attributes.is_empty() && n.inputs().len() == 1 => logistic(b, &x),
            "Neg" => Ok(b.multiplication(&x, &scalar(b, -1.)?)?),
            "Exp" => Ok(b.exponent(&x)?),
            "ReduceL2" | "ReduceSumSquare" | "ReduceMin" | "ReduceMax" | "ReduceMean"
            | "ReduceSum" => {
                if !matches!(n.inputs().len(), 1 | 2)
                    || !n.attributes.iter().all(|(k, v)| {
                        matches!(k.as_str(), "keepdims" | "noop_with_empty_axes")
                            && matches!(v.as_int(), Some(0 | 1))
                    })
                {
                    return Err(format!(
                        "{op} requires data, optional axes and boolean reduction attributes"
                    )
                    .into());
                }
                let mut axes = if n.inputs().len() == 1 {
                    if n.attr("noop_with_empty_axes").and_then(|a| a.as_int()) == Some(1) {
                        // Composite reductions still apply their elementwise operations.
                        if matches!(op, "ReduceL2" | "ReduceSumSquare") {
                            return Err(format!(
                                "{op} without reduction axes requires elementwise lowering"
                            )
                            .into());
                        }
                        return Ok(x);
                    }
                    (0..x.shape().len() as i64).collect()
                } else {
                    let axes = param(1)?;
                    if axes.is_empty() || dims(g, input(n, 1)?)? != [axes.len()] {
                        return Err(format!("{op} requires a nonempty constant axis vector").into());
                    }
                    axes
                };
                let tiled = x.shape() != dims(g, id)?;
                if tiled && op == "ReduceMean" && implicit_batch(g, id, &dims(g, id)?) {
                    let mut logical = dims(g, id)?;
                    if n.inputs().len() != 2
                        || axes.len() != 1
                        || n.attr("keepdims").and_then(|a| a.as_int()) != Some(0)
                        || x.shape() != &logical[1..]
                    {
                        return Err("expected a single squeezed axis for a rank-five mean".into());
                    }
                    let axis = nxrt_ir::try_resolve_axis(axes[0], logical.len())
                        .ok_or("invalid mean axis")?;
                    logical.remove(axis);
                    if logical != target {
                        return Err("inconsistent squeezed mean shape".into());
                    }
                    if axis == 0 {
                        return Ok(x);
                    }
                    axes[0] = (axis - 1) as i64;
                } else if tiled && n.inputs().len() == 2 {
                    if axes != [1] || !matches!(op, "ReduceMin" | "ReduceMax") {
                        return Err(format!("{op} cannot map axes {axes:?} to tiled input").into());
                    }
                    axes = vec![2, 3];
                }
                let t = match op {
                    "ReduceL2" => b.reduction_l2_norm(&x, &axes)?,
                    "ReduceSumSquare" => b.reduction_sum_square(&x, &axes)?,
                    "ReduceMin" => b.reduction_minimum(&x, &axes)?,
                    "ReduceMax" => b.reduction_maximum(&x, &axes)?,
                    "ReduceMean" => b.reduction_mean(&x, &axes)?,
                    _ => b.reduction_sum(&x, &axes)?,
                };
                if tiled {
                    reshape(b, &t, &target)
                } else if n.attr("keepdims").and_then(|a| a.as_int()) == Some(0) {
                    squeeze(b, &t, &axes, &target)
                } else {
                    Ok(t)
                }
            }
            _ => {
                let args = n
                    .input_values()
                    .map(|v| self.value(v))
                    .collect::<Result<Vec<_>>>()?;
                if op == "Attention"
                    && args.len() == 4
                    && n.input_values()
                        .take(3)
                        .all(|v| g.value(v).dtype() == DataType::Float32)
                {
                    return Ok(lower::op_with_mask(
                        &self.b,
                        n,
                        g.effective_opset(n).unwrap_or(0),
                        &args[..3],
                        true,
                        match g.value(input(n, 3)?).dtype() {
                            DataType::Bool => lower::Mask::Boolean(&args[3]),
                            DataType::Float32 => lower::Mask::Additive(&args[3]),
                            _ => return Err("expected Bool or FP32 attention mask".into()),
                        },
                        self.policy,
                    )?);
                }
                let version = g.effective_opset(n).unwrap_or(0);
                if let Some(adjusted) = self.range.adjust(g, n) {
                    // Only opt-in reduced statistics replace a wider stash.
                    // Explicit half statistics follow the ordinary lowering.
                    return Ok(lower::group_norm(&self.b, &adjusted, version, &args, true)?);
                }
                Ok(lower::op_with_mask(
                    &self.b,
                    n,
                    version,
                    &args,
                    true,
                    lower::Mask::None,
                    self.policy,
                )?)
            }
        }
    }
}

pub(super) fn plan(g: &Graph) -> nxrt_ep_api::Result<lower::Plan> {
    Normalization::default().plan(g)
}
impl Normalization {
    pub(crate) fn plan(self, g: &Graph) -> nxrt_ep_api::Result<lower::Plan> {
        if g.outputs()
            .iter()
            .any(|&id| g.value(id).dtype() != DataType::Float32)
        {
            return Err(error("expected FP32 graph outputs"));
        }
        self.borrowed_plan(g, &HashMap::new())
    }
}

// Only data operands can carry reduced activations. Shape and scale inputs
// keep their own types and are checked by the corresponding lowering.
fn reduced_view(n: &Node) -> bool {
    matches!(
        n.op_type.as_str(),
        "Transpose" | "Reshape" | "Slice" | "Resize" | "Unsqueeze" | "Expand"
    )
}
fn reduced_binary(n: &Node) -> bool {
    matches!(n.op_type.as_str(), "Add" | "Sub" | "Mul")
}

fn reduced_activation(n: &Node, slot: u32) -> bool {
    n.op_type == "Concat"
        || (n.op_type == "RotaryEmbedding" && slot < 3)
        || (matches!(n.op_type.as_str(), "GeGLU" | "SwiGLU") && slot < 2)
        || slot == 0
            && matches!(
                n.op_type.as_str(),
                "Conv" | "GroupNormalization" | "LayerNormalization" | "RMSNormalization" | "Swish"
            )
}

// A fixed row selection preserves the activation dtype. The index operand
// stays integral and gather_runs validates bounds and the output shape.
fn reduced_rows(g: &Graph, n: &Node) -> bool {
    let [Some(data), Some(indices)] = *n.inputs() else {
        return false;
    };
    n.op_type == "Gather"
        && !g.is_constant_initializer(data)
        && g.is_constant_initializer(indices)
        && g.value(indices).dtype() == DataType::Int64
        && dims(g, indices).is_ok_and(|d| d.len() == 1)
}

fn reduced_result(g: &Graph, n: &Node, v: ValueId) -> bool {
    if n.op_type == "Gather" && !reduced_rows(g, n) {
        let [Some(table), Some(_)] = *n.inputs() else {
            return false;
        };
        return g.is_constant_initializer(table)
            && matches!(
                g.value(table).dtype(),
                DataType::Float16 | DataType::BFloat16
            )
            && g.value(v).dtype() == g.value(table).dtype()
            && private_fp32_consumers(g, v);
    }
    let dtype = g.value(v).dtype();
    reduced(dtype)
        && !g.value(v).is_graph_output()
        && (n.op_type == "Gemm"
            || matches!(n.op_type.as_str(), "CausalConvWithState" | "Attention")
            || ((reduced_binary(n) || reduced_activation(n, 0))
                && n.input_values().all(|v| g.value(v).dtype() == dtype))
            || ((reduced_view(n) || reduced_rows(g, n))
                && n.input_values()
                    .next()
                    .is_some_and(|id| g.value(id).dtype() == dtype))
            || (n.op_type == "Cast"
                && casts_to(n, dtype)
                && n.input_values()
                    .next()
                    .is_some_and(|x| g.value(x).dtype() == DataType::Float32)))
        && g.uses(v).iter().all(|&(id, slot)| {
            let next = g.node(id);
            (next.op_type == "Attention" && slot < 3)
                || (reduced_activation(next, slot)
                    && next.output_values().all(|v| g.value(v).dtype() == dtype))
                || (slot == 1
                    && next.op_type == "Conv"
                    && n.op_type == "Reshape"
                    && projection::reduced_filter(g, v).is_some()
                    && next.output_values().all(|y| g.value(y).dtype() == dtype))
                || (reduced_binary(next)
                    && slot < 2
                    && next
                        .input_values()
                        .chain(next.output_values())
                        .all(|v| g.value(v).dtype() == dtype))
                || slot == 0
                    && (matches!(next.op_type.as_str(), "Gemm" | "CausalConvWithState")
                        || reduced_view(next)
                        || reduced_rows(g, next)
                        || n.op_type != "Cast" && next.op_type == "Cast" && casts_to_fp32(next))
        })
}

fn casts_to_fp32(n: &Node) -> bool {
    casts_to(n, DataType::Float32)
}
fn casts_to(n: &Node, dtype: DataType) -> bool {
    n.inputs().len() == 1
        && n.attributes.len() == 1
        && n.attr("to").and_then(|a| a.as_int()) == Some(dtype.to_onnx().into())
}
fn private_fp32_consumers(g: &Graph, out: ValueId) -> bool {
    !g.value(out).is_graph_output()
        && !g.uses(out).is_empty()
        && g.uses(out).iter().all(|&(id, slot)| {
            let next = g.node(id);
            slot == 0
                && next.op_type == "Cast"
                && casts_to_fp32(next)
                && matches!(next.outputs(), [Some(y)] if g.value(*y).dtype() == DataType::Float32)
        })
}

fn unsqueezed_source(g: &Source, out: ValueId) -> Option<ValueId> {
    let view = producer(g, out, "Unsqueeze").ok()?;
    let [Some(src), Some(axes)] = *view.inputs() else {
        return None;
    };
    let values = ints(g, axes).ok()?;
    (view.attributes.is_empty()
        && g.value(src).dtype() == g.value(out).dtype()
        && dims(g, axes).ok()? == [values.len()]
        && nxrt_ir::shape_transform::unsqueeze(&dims(g, src).ok()?, &values, 1).ok()?
            == dims(g, out).ok()?)
    .then_some(src)
}

// Normalize integer coordinates before narrowing to FP16. In particular,
// an absolute sample index may exceed 65504 while its time is small.
fn scaled_integer(g: &Source, n: &Node) -> Option<(ValueId, (usize, Transform))> {
    let [Some(x), Some(k)] = *n.inputs() else {
        return None;
    };
    let [Some(out)] = *n.outputs() else {
        return None;
    };
    if n.op_type != "Div" || !n.attributes.is_empty() || g.value(out).dtype() != DataType::Float32 {
        return None;
    }
    let cast = producer(g, x, "Cast").ok()?;
    let id = input(cast, 0).ok()?;
    if !casts_to_fp32(cast)
        || g.value(x).dtype() != DataType::Float32
        || g.value(id).dtype() != DataType::Int64
        || [id, x, out]
            .iter()
            .any(|&v| dims(g, v).map_or(true, |d| !d.is_empty()))
    {
        return None;
    }
    let divisor = scalar_float(g, k).ok()?;
    if !divisor.is_finite() || divisor == 0. {
        return None;
    }
    let slot = g.inputs().iter().position(|&v| v == id)?;
    Some((out, (slot, Transform::IntegerRatio(divisor))))
}

// Read the original FP32 surface before FP16 rounding. Only an explicit
// return to FP32 can consume the resulting private integer value.
fn truncating_feed(g: &Graph, n: &Node) -> Option<(ValueId, usize)> {
    if n.op_type != "Cast" || !casts_to(n, DataType::Int64) {
        return None;
    }
    let [Some(out)] = *n.outputs() else {
        return None;
    };
    let x = n.inputs()[0]?;
    if g.value(x).dtype() != DataType::Float32
        || g.value(out).dtype() != DataType::Int64
        || !private_fp32_consumers(g, out)
        || dims(g, x).ok()? != dims(g, out).ok()?
    {
        return None;
    }
    Some((out, g.inputs().iter().position(|&v| v == x)?))
}

pub(super) fn truncate(x: f32) -> f32 {
    (x as i64) as f32
}

fn promoted_inputs(
    g: &Source,
    order: &[nxrt_ir::NodeId],
    masks: &HashMap<ValueId, (usize, mask::Visibility)>,
    indices: &HashMap<ValueId, Transform>,
    offsets: &HashMap<ValueId, (usize, mask::Offsets)>,
) -> Result<HashSet<ValueId>> {
    // INT64 feeds can be cast once while writing the input surface
    // when every use up to the explicit FP32 or Bool cast only rearranges or
    // replicates the values. Never use floating point for integer math.
    let mut promoted: HashSet<_> = masks.keys().copied().collect();
    for &v in g.inputs() {
        if !indices.contains_key(&v)
            && matches!(g.value(v).dtype(), DataType::Bool | DataType::Int64)
        {
            promoted.insert(v);
        }
    }
    for &v in g.initializers().keys() {
        if g.value(v).dtype() == DataType::Bool && g.is_constant_initializer(v) {
            promoted.insert(v);
        }
    }
    if promoted.is_empty() {
        return Ok(promoted);
    }
    for &node in order {
        let n = g.node(node);
        if let [Some(out)] = n.outputs()
            && private_comparison(g, n, *out)
            && g.uses(*out)
                .iter()
                .any(|&(id, _)| matches!(g.node(id).op_type.as_str(), "And" | "Or"))
        {
            promoted.insert(*out);
        }
        // An expanded binary scalar is already a canonical mask segment.
        if n.op_type == "Cast"
            && casts_to(n, DataType::Bool)
            && let Some(x) = n.inputs()[0]
            && g.value(x).dtype() == DataType::Float32
            && let Ok(expand) = producer(g, x, "Expand")
            && let Ok(value) = input(expand, 0).and_then(|v| scalar_float(g, v))
            && matches!(value, 0.0 | 1.0)
            && let [Some(out)] = n.outputs()
            && g.value(*out).dtype() == DataType::Bool
        {
            promoted.insert(*out);
        }
        for (slot, value) in n.inputs().iter().enumerate() {
            let Some(value) = value.filter(|v| promoted.contains(v)) else {
                continue;
            };
            let &[Some(out)] = n.outputs() else {
                return Err("feed promotion requires a single output".into());
            };
            if slot == 0
                && n.op_type == "Cast"
                && g.value(out).dtype() == DataType::Float32
                && casts_to_fp32(n)
            {
                continue;
            }
            if masks.contains_key(&out) || offsets.contains_key(&out) {
                continue;
            }
            if n.op_type == "Where"
                && n.inputs().len() == 3
                && n.attributes.is_empty()
                && g.value(out).dtype() == DataType::Int64
                && n.input_values().enumerate().all(|(i, v)| {
                    if i == 0 {
                        promoted.contains(&v) && g.value(v).dtype() == DataType::Bool
                    } else {
                        (promoted.contains(&v) || g.is_constant_initializer(v))
                            && g.value(v).dtype() == DataType::Int64
                    }
                })
            {
                promoted.insert(out);
                continue;
            }
            // Keep visibility separate from floating-point additive bias.
            // View changes and logical operations preserve canonical zero/one values.
            if g.value(value).dtype() == DataType::Bool {
                match (slot, n.op_type.as_str(), g.value(out).dtype()) {
                    (0, "Unsqueeze" | "Expand" | "Reshape", DataType::Bool)
                        if n.inputs().len() == 2 && n.attributes.is_empty() =>
                    {
                        promoted.insert(out);
                    }
                    (_, "Concat", DataType::Bool)
                        if n.input_values().all(|v| {
                            promoted.contains(&v) && g.value(v).dtype() == DataType::Bool
                        }) =>
                    {
                        promoted.insert(out);
                    }
                    (_, "And" | "Or", DataType::Bool)
                        if n.inputs().len() == 2
                            && n.attributes.is_empty()
                            && n.input_values().all(|v| {
                                promoted.contains(&v) && g.value(v).dtype() == DataType::Bool
                            }) =>
                    {
                        promoted.insert(out);
                    }
                    (3, "Attention", DataType::Float32) if n.inputs().len() == 4 => {}
                    (0, "Where", DataType::Float32) if n.inputs().len() == 3 => {}
                    _ => {
                        return Err(
                            format!("unsupported Bool mask use at {node:?} input {slot}").into(),
                        );
                    }
                }
                continue;
            }
            match (slot, n.op_type.as_str(), g.value(out).dtype()) {
                (0, "Gather", DataType::Int64)
                    if n.inputs().len() == 2
                        && n.inputs()[1].is_some_and(|idx| g.is_constant_initializer(idx)) =>
                {
                    promoted.insert(out);
                }
                (0, "ArgMax", DataType::Int64) if movement::row_selector(g, n).is_some() => {}
                (0, "Cast", DataType::Bool) if casts_to(n, DataType::Bool) => {
                    promoted.insert(out);
                }
                (_, "Concat", DataType::Int64)
                    if n.input_values().all(|id| {
                        (promoted.contains(&id) || g.is_constant_initializer(id))
                            && g.value(id).dtype() == DataType::Int64
                    }) =>
                {
                    promoted.insert(out);
                }
                (0, "Expand" | "Unsqueeze" | "Reshape", DataType::Int64)
                    if n.inputs().len() == 2 && n.attributes.is_empty() =>
                {
                    promoted.insert(out);
                }
                _ => {
                    return Err(format!(
                        "INT64 feed reaches {} input {slot} at {node:?} before a Cast to FP32 or Bool",
                        n.op_type
                    )
                    .into());
                }
            }
        }
    }
    if g.outputs().iter().any(|v| promoted.contains(v)) {
        return Err("cannot expose a promoted integer or mask output".into());
    }
    Ok(promoted)
}

#[cfg(test)]
fn build(g: &Graph) -> Result<lower::Plan> {
    build_source(&Source::from(g), Normalization::default())
}
#[cfg(test)]
pub(super) fn borrowed_plan(
    g: &Graph,
    weights: &PartitionWeights<'_>,
) -> nxrt_ep_api::Result<lower::Plan> {
    Normalization::default().borrowed_plan(g, weights)
}
impl Normalization {
    pub(crate) fn borrowed_plan(
        self,
        g: &Graph,
        weights: &PartitionWeights<'_>,
    ) -> nxrt_ep_api::Result<lower::Plan> {
        self.partition_plan(g, weights, true)
    }
    pub(super) fn partition_plan(
        self,
        g: &Graph,
        weights: &PartitionWeights<'_>,
        materialize: bool,
    ) -> nxrt_ep_api::Result<lower::Plan> {
        let index_table = |n: &Node| {
            if !n.is_default_domain() || n.op_type != "Gather" {
                return None;
            }
            let id = n.inputs().first().copied().flatten()?;
            let v = g.value(id);
            (matches!(v.dtype(), DataType::Int32 | DataType::Int64)
                && v.shape().len() == 1
                && g.is_initializer(id))
            .then_some(id)
        };
        let mask_input = |n: &Node| {
            n.is_default_domain()
                && n.op_type == "And"
                && n.input_values().any(|v| {
                    g.value(v).shape().len() > 4
                        && g.value(v).dtype() == DataType::Bool
                        && (g.is_constant_initializer(v) || weights.contains_key(&v))
                })
        };
        let static_program = g
            .outputs()
            .iter()
            .any(|&v| !nxrt_ir::is_fully_static(g.value(v).shape()))
            || g.nodes().values().any(|n| {
                // Fold immutable integer masks before testing tensor eligibility.
                // In particular, adjacent positions can alias after FP16 narrowing.
                n.domain().is_empty()
                    && (index_table(n).is_some()
                        || matches!(n.op_type.as_str(), "Shape" | "Size")
                        || mask_input(n)
                        || (matches!(
                            n.op_type.as_str(),
                            "Less" | "Greater" | "Equal" | "LessOrEqual" | "GreaterOrEqual"
                        ) && n
                            .input_values()
                            .all(|v| g.value(v).dtype() == DataType::Int64)
                            && n.input_values().any(|v| g.is_constant_initializer(v))))
            });
        if weights.is_empty() && !static_program {
            return build_source(
                &Source {
                    materialize,
                    ..Source::from(g)
                },
                self,
            )
            .map_err(error);
        }
        let mut private = g.clone();
        let mut slots = Vec::new();
        for (slot, &id) in g.inputs().iter().enumerate() {
            if !weights.contains_key(&id) {
                slots.push(slot);
            }
        }
        private.set_inputs(slots.iter().map(|&i| g.inputs()[i]).collect());
        if static_program {
            // The folder reads owned constants. Expose only small, certified
            // integer tables and boolean masks, with one aggregate byte cap per partition.
            let mut remaining = 8192;
            let masks = g
                .nodes()
                .values()
                .filter(|n| mask_input(n))
                .flat_map(|n| n.input_values())
                .filter(|&id| g.value(id).dtype() == DataType::Bool);
            for id in g.nodes().values().filter_map(index_table).chain(masks) {
                if !weights.contains_key(&id)
                    || matches!(private.initializer(id), Some(WeightRef::Inline(_)))
                {
                    continue;
                }
                let dtype = private.value(id).dtype();
                let source = Source {
                    graph: &private,
                    ports: g.inputs(),
                    weights: Some(weights),
                    materialize,
                };
                if let Ok(t) = constant(&source, id, dtype)
                    && t.data.len() <= remaining
                    && (dtype == DataType::Bool || t.dims[0] <= 1024)
                {
                    remaining -= t.data.len();
                    let tensor = nxrt_ir::TensorData::from_raw(dtype, t.dims, t.data.to_vec());
                    private.set_initializer(id, WeightRef::Inline(tensor.into()));
                }
            }
            nxrt_ep_ops::optimize::fold_static_partition(&mut private, "ane").map_err(error)?;
        }
        let mut plan = build_source(
            &Source {
                graph: &private,
                ports: g.inputs(),
                weights: Some(weights),
                materialize,
            },
            self,
        )
        .map_err(error)?;
        // The ABI still supplies every original boundary slot.
        for (slot, transform) in plan.inputs.values_mut() {
            *slot = slots[*slot];
            if let Some(Transform::Fourier(f)) = transform {
                f.subtract = f.subtract.map(|rhs| slots[rhs]);
            }
        }
        Ok(plan)
    }
}
// During discovery a symbolic input can still determine the output
// extents. The probe and each concrete lowering require resolved outputs.
pub(super) fn mixed_ports(g: &Graph) -> bool {
    g.inputs()
        .iter()
        .any(|&id| g.value(id).dtype() == DataType::Float32)
        && !g.outputs().is_empty()
        && g.outputs()
            .iter()
            .all(|&id| g.value(id).dtype() == DataType::Float16)
        && (super::dynamic::needed(g)
            || g.outputs()
                .iter()
                .all(|&id| nxrt_ir::is_fully_static(g.value(id).shape())))
}

fn private_comparison(g: &Graph, n: &Node, out: ValueId) -> bool {
    matches!(
        n.op_type.as_str(),
        "Less" | "Greater" | "LessOrEqual" | "GreaterOrEqual"
    ) && n.attributes.is_empty()
        && n.inputs().len() == 2
        && n.input_values()
            .all(|v| g.value(v).dtype() == DataType::Float32)
        && g.value(out).dtype() == DataType::Bool
        && !g.value(out).is_graph_output()
        && g.uses(out).iter().all(|&(user, slot)| {
            let consumer = g.node(user);
            (matches!(consumer.op_type.as_str(), "And" | "Or") && slot < 2)
                || slot == 0
                    && (consumer.op_type == "Where"
                        || (consumer.op_type == "Cast" && casts_to_fp32(consumer)))
                    && consumer
                        .output_values()
                        .all(|v| g.value(v).dtype() == DataType::Float32)
        })
}

fn build_source(g: &Source, policy: Normalization) -> Result<lower::Plan> {
    if g.inputs().is_empty() || g.outputs().is_empty() {
        return Err("provide a graph with runtime inputs and computed outputs".into());
    }
    let half_output = mixed_ports(g);
    let order = g.topological_order()?;
    let mut captured = HashSet::new();
    let converted = order
        .iter()
        .filter_map(|&id| {
            let n = g.node(id);
            truncating_feed(g, n)
                .map(|(out, slot)| (out, (slot, Transform::Truncate)))
                .or_else(|| scaled_integer(g, n))
        })
        .collect::<HashMap<_, _>>();
    let masks = order
        .iter()
        .filter_map(|&id| mask::Visibility::detect(g, g.node(id), &mut captured))
        .collect::<HashMap<_, _>>();
    let mut selector_values = HashSet::new();
    let selectors = order
        .iter()
        .filter_map(|&id| {
            let n = g.node(id);
            if n.op_type != "ArgMax" {
                return None;
            }
            let spec = if let Some((slot, batch, last)) = movement::row_selector(g, n) {
                (slot, batch, last, None)
            } else {
                let (slot, batch, last, target) =
                    movement::matching_selector(g, n, &mut selector_values)?;
                (slot, batch, last, Some(target))
            };
            Some((n.outputs()[0]?, spec))
        })
        .collect::<HashMap<_, _>>();
    let indices = g
        .inputs()
        .iter()
        .filter_map(|&id| {
            movement::index_rows(g, id)
                .map(Transform::Indices)
                .or_else(|| movement::embedding_feed(g, id, &selector_values))
                .map(|t| (id, t))
        })
        .collect::<HashMap<_, _>>();
    captured.extend(selector_values);
    let offsets = order
        .iter()
        .filter_map(|&id| mask::Offsets::detect(g, g.node(id), &mut captured))
        .collect::<HashMap<_, _>>();
    let scatters = order
        .iter()
        .filter_map(|&id| mask::PrefixRows::detect(g, g.node(id), &mut captured))
        .collect::<HashMap<_, _>>();
    let mut regions = HashMap::new();
    let routes = routing::bounds(g, &order, &mut regions, &mut captured)?;
    let promoted = promoted_inputs(g, &order, &masks, &indices, &offsets)?;
    let mut live: HashSet<_> = g.outputs().iter().copied().collect();
    let mut filters = HashMap::new();
    for &id in order.iter().rev() {
        let n = g.node(id);
        if n.input_values().next().is_none()
            || !n.domain().is_empty()
            || !n.overload.is_empty()
            || n.has_runtime_artifact()
            || !vision::supported_opset(g, n)
            || n.outputs().is_empty()
            || n.outputs().iter().any(|o| {
                o.is_none_or(|v| {
                    g.value(v).dtype() != DataType::Float32
                        && !(half_output && g.value(v).dtype() == DataType::Float16)
                        && !captured.contains(&v)
                        && !converted.contains_key(&v)
                        && !promoted.contains(&v)
                        && !selectors.contains_key(&v)
                        && !routes.contains_key(&v)
                        && !private_comparison(g, n, v)
                        && !reduced_result(g, n, v)
                        && !projection::bf16_round_trip(g, n, v)
                })
            })
            || (!matches!(
                n.op_type.as_str(),
                "Resize" | "Slice" | "Clip" | "Pad" | "CausalConvWithState" | "LinearAttention"
            ) && !(n.op_type == "Attention" && n.inputs().len() == 7)
                && n.inputs().iter().any(Option::is_none))
        {
            return Err(format!(
                "{id:?} {} requires a supported FP32 or internal FP16/BF16 projection signature with populated operands at opset {:?}", n.op_type, g.effective_opset(n)
            )
            .into());
        }
        if matches!(
            n.op_type.as_str(),
            "Split" | "CausalConvWithState" | "LinearAttention" | "TopK"
        ) {
            // Packed head fusion may have bypassed every output.
            if n.outputs().iter().flatten().any(|v| live.contains(v)) {
                live.extend(n.input_values());
            }
            continue;
        }
        let &[Some(out)] = n.outputs() else {
            return Err(format!(
                "{} at {id:?} has {} outputs, expected one result for ANE lowering",
                n.op_type,
                n.outputs().len()
            )
            .into());
        };
        // Validate even reshapes bypassed by a fusion. A runtime shape
        // override must not be silently replaced by the inferred dimensions.
        if n.op_type == "Reshape" {
            let shape = nxrt_ir::shape_transform::reshape(
                &dims(g, input(n, 0)?)?,
                &ints(g, input(n, 1)?)?,
                n.attr("allowzero").and_then(|v| v.as_int()) == Some(1),
            )?;
            if shape != dims(g, out)? {
                return Err(format!("inconsistent Reshape target at {id:?}").into());
            }
        }
        if !live.contains(&out) {
            continue;
        }
        if matches!(n.op_type.as_str(), "ScatterElements" | "ScatterND")
            && let Some(region) = regions.get(&out)
        {
            live.extend(region.sources());
            continue;
        }
        if selectors.contains_key(&out)
            || masks.contains_key(&out)
            || offsets.contains_key(&out)
            || converted.contains_key(&out)
        {
            // Only the transformed branch skips the original feed.
            continue;
        }
        if scatters.contains_key(&out) {
            live.insert(input(n, 2)?);
            continue;
        }
        if n.op_type == "Attention" && n.inputs().len() == 7 {
            let r = mask::full_prefix(g, n)?;
            captured.insert(input(n, 6)?);
            live.extend(r.sources());
            regions.insert(out, r);
            continue;
        }
        if let Some(r) =
            Region::detect(g, n).map_err(|e| format!("matching {id:?} {}: {e}", n.op_type))?
        {
            live.extend(r.sources());
            regions.insert(out, r);
        } else if matches!(
            n.op_type.as_str(),
            "Reshape" | "Transpose" | "Unsqueeze" | "Mul" | "Expand"
        ) && let Some(view) = projection::FilterView::detect(g, out)
        {
            filters.insert(out, view);
        } else if n.op_type == "Gemm" {
            // Gemm packs its parameters directly from their initializers.
            // Other consumers and graph outputs keep shared casts live.
            live.insert(input(n, 0)?);
        } else {
            live.extend(n.input_values());
        }
    }
    let mut c = Compiler {
        policy,
        range: range::RangePlan::new(g, policy.group, &regions),
        g,
        b: Builder::new(),
        values: HashMap::new(),
        filters,
    };
    let mut inputs = HashMap::new();
    for (slot, &id) in g.inputs().iter().enumerate() {
        // A plugin may preserve original boundary slots after replacing every
        // use of a proven constant with its private initializer.
        if g.is_initializer(id) && g.uses(id).is_empty() && !g.value(id).is_graph_output() {
            continue;
        }
        if let Some(Transform::Embedding { .. }) = indices.get(&id) {
            continue;
        }
        if let Some(&Transform::Indices(rows)) = indices.get(&id) {
            let port = match dims(g, id)?[..] {
                [] => c.b.placeholder([1], ane::DataType::UInt16)?,
                [n] => c.b.placeholder([n], ane::DataType::UInt16)?,
                [m, n] => c.b.placeholder([m, n], ane::DataType::UInt16)?,
                _ => return Err("expected scalar, vector or matrix indices".into()),
            };
            inputs.insert(port, (slot, Some(Transform::Indices(rows))));
            c.values.insert(id, port);
            continue;
        }
        if half_output && g.value(id).dtype() == DataType::Float16 {
            let port = lower::source(&c.b, &dims(g, id)?, None)?;
            inputs.insert(port, (slot, None));
            c.values.insert(id, port);
            continue;
        }
        if g.value(id).dtype() != DataType::Float32 && !promoted.contains(&id) {
            return Err(
                "expected FP32 runtime inputs, Bool masks or INT64 inputs cast to FP32 or Bool"
                    .into(),
            );
        }
        let t = match dims(g, id)?[..] {
            [1, n] if n > 16384 && n % 128 == 0 => {
                c.b.placeholder([1, 1, n / 128, 128], Float32)?
            }
            // MIL uses one lane for a logical scalar, including promoted predicates.
            [] => c.b.placeholder([1], Float32)?,
            [a] => c.b.placeholder([a], Float32)?,
            [a, b] => c.b.placeholder([a, b], Float32)?,
            [a, b, d] => c.b.placeholder([a, b, d], Float32)?,
            [a, b, d, e] => c.b.placeholder([a, b, d, e], Float32)?,
            // Higher ranks require dense views. Only rank-five feeds also
            // support the validated video patch and block permutations.
            ref shape
                if shape.len() >= 5
                    && !g.value(id).is_graph_output()
                    && g.uses(id).into_iter().all(|(consumer, slot)| {
                        let op = g.node(consumer);
                        slot == 0
                            && (op.op_type == "Reshape"
                                || (shape.len() == 5
                                    && (op.op_type == "Pad"
                                        || (matches!(
                                            op.op_type.as_str(),
                                            "Transpose" | "Conv" | "Cast"
                                        ) && op.output_values().all(|v| !live.contains(&v))))))
                    }) =>
            {
                c.b.placeholder(
                    dense_video_shape(shape).ok_or("dense input view exceeds MIL extent")?,
                    Float32,
                )?
            }
            [1, a, b, h, w] if implicit_batch(g, id, &[1, a, b, h, w]) => {
                c.b.placeholder([a, b, h, w], Float32)?
            }
            _ => {
                return Err(
                    "expected scalar or rank 1..4 FP32 input or a supported dense layout view"
                        .into(),
                );
            }
        };
        inputs.insert(t, (slot, None));
        c.values.insert(id, t);
    }
    let coordinates = fourier::Coordinates::bind(g, &order, &live, &c.b, &mut inputs)?;
    // Only an overlap-add result can introduce an NCW time tile. Never
    // infer this layout from a rank mismatch in an unrelated graph.
    let mut tiled = HashMap::new();
    for id in order {
        let n = g.node(id);
        if n.op_type == "TopK" {
            if n.outputs().iter().flatten().any(|v| live.contains(v)) {
                c.top_k(n)?;
            }
            continue;
        }
        if n.op_type == "LinearAttention" {
            if n.outputs().iter().flatten().any(|v| live.contains(v)) {
                c.linear_attention(n, &live)
                    .map_err(|e| format!("lowering LinearAttention {id:?}: {e}"))?;
            }
            continue;
        }
        if n.op_type == "CausalConvWithState" {
            if n.outputs().iter().flatten().any(|v| live.contains(v)) {
                c.causal_conv(n, &live)
                    .map_err(|e| format!("lowering CausalConvWithState {id:?}: {e}"))?;
            }
            continue;
        }
        if n.op_type == "Split" {
            if n.outputs().iter().flatten().any(|v| live.contains(v)) {
                let tile = tiled.get(&input(n, 0)?).copied();
                c.split(n, tile.is_some())
                    .map_err(|e| format!("lowering Split {id:?}: {e}"))?;
                if let Some(tile) = tile {
                    tiled.extend(n.outputs().iter().flatten().map(|&v| (v, tile)));
                }
            }
            continue;
        }
        let out = n.outputs()[0].unwrap();
        if !live.contains(&out) {
            continue;
        }
        if n.op_type == "Gather"
            && let Some(t @ Transform::Embedding { .. }) = indices.get(&input(n, 1)?)
        {
            let ids = input(n, 1)?;
            let slot = g
                .inputs()
                .iter()
                .position(|&v| v == ids)
                .ok_or("missing embedding indices")?;
            let shape = dims(g, out)?;
            let port = match shape[..] {
                [batch, len, width] => c.b.placeholder([batch, len, width], Float32)?,
                [len, width] => c.b.placeholder([len, width], Float32)?,
                _ => return Err("expected vector or matrix embedding indices".into()),
            };
            inputs.insert(port, (slot, Some(t.clone())));
            c.values.insert(out, port);
            continue;
        }
        if let Some((slot, rows)) = scatters.get(&out) {
            let updates = c.value(input(n, 2)?)?;
            let (ports, y) = rows.bind(&c.b, &updates)?;
            for (level, ids) in ports.into_iter().enumerate() {
                inputs.insert(
                    ids,
                    (*slot, Some(Transform::PrefixRows(rows.clone(), level))),
                );
            }
            c.values.insert(out, y);
            continue;
        }
        if let Some((slot, transform)) = converted.get(&out) {
            let shape = dims(g, out)?;
            let port = c.b.placeholder(
                [nxrt_ir::checked_numel(&shape).ok_or("invalid cast dimensions")?],
                Float32,
            )?;
            inputs.insert(port, (*slot, Some(transform.clone())));
            c.values.insert(
                out,
                if shape.len() <= 1 {
                    port
                } else {
                    reshape(&c.b, &port, &shape)?
                },
            );
            continue;
        }
        if let Some(&(slot, batch, last, target)) = selectors.get(&out) {
            let port = c.b.placeholder([batch], ane::DataType::UInt16)?;
            inputs.insert(port, (slot, Some(Transform::RowSelector { last, target })));
            c.values.insert(out, port);
            continue;
        }
        if let Some((slot, offset)) = offsets.get(&out) {
            let port =
                c.b.placeholder([offset.batch, offset.columns.len()], ane::DataType::UInt16)?;
            inputs.insert(port, (*slot, Some(Transform::Offsets(offset.clone()))));
            c.values.insert(out, port);
            continue;
        }
        if let Some((slot, mask)) = masks.get(&out) {
            let (port, visibility) = mask.bind(&c.b)?;
            inputs.insert(port, (*slot, Some(Transform::Mask(mask.clone()))));
            let target = dims(g, out)?;
            let visibility = if matches!(mask, mask::Visibility::Nonzero { .. })
                && visibility.shape() != target
            {
                reshape(&c.b, &visibility, &target)?
            } else {
                visibility
            };
            c.values.insert(out, visibility);
            continue;
        }
        let packed = time_layout(g, n, regions.get(&out), &tiled)
            .map_err(|e| format!("checking {id:?} {} time layout: {e}", n.op_type))?;
        let t = if let Some(r) = regions.remove(&out) {
            c.region(r, out)
        } else if n.op_type == "Range" && routes.contains_key(&out) {
            routing::range(g, n, out).and_then(|r| embed(&c.b, &[r.len()], r.into_iter()))
        } else if n.op_type == "ConstantOfShape" {
            routing::zeros(g, &c.b, n, out)
        } else if matches!(n.op_type.as_str(), "Gather" | "ScatterND")
            && routes.contains_key(&input(n, 1)?)
        {
            c.route(n)
        } else {
            c.node(n, out)
        }
        .map_err(|e| format!("lowering {id:?} {}: {e}", n.op_type))?;
        let shape = if c.filters.contains_key(&out) {
            lower::constant_shape(g, out, dims(g, out)?)
        } else {
            surface_shape(g, out, dims(g, out)?)
        };
        if packed {
            if !tiled_time(&shape, t.shape()) {
                return Err(format!(
                    "{id:?} {} invalid time tiles {:?} for {shape:?}",
                    n.op_type,
                    t.shape()
                )
                .into());
            }
            tiled.insert(out, [t.shape()[2], t.shape()[3]]);
        } else if t.shape() != shape
            && !(shape.is_empty()
                && t.shape() == [1]
                && (matches!(n.op_type.as_str(), "Cast" | "CastLike" | "Gather")
                    || (matches!(n.op_type.as_str(), "Sub" | "Add" | "Mul" | "Div" | "Clip")
                        && n.input_values()
                            .all(|v| dims(g, v).is_ok_and(|d| d.is_empty())))))
            && !(matches!(shape.as_slice(),[1,n] if *n>16384)
                && t.shape() == [1, 1, shape[1] / 128, 128])
        {
            return Err(format!(
                "{id:?} {} inferred {:?}, expected {shape:?}",
                n.op_type,
                t.shape()
            )
            .into());
        }
        // Match only after ordinary lowering validated every operator and shape.
        // The native builder prunes the replaced path from the requested outputs.
        let t = if let Some(table) = fourier::fixed(g, &c.b, n, out) {
            table?
        } else if let Some(&view) = coordinates.get(&out) {
            view
        } else if let Some((slot, fourier)) = Fourier::detect(g, n, out) {
            let port = c.b.placeholder([shape[0], shape[1]], Float32)?;
            inputs.insert(port, (slot, Some(Transform::Fourier(fourier))));
            port
        } else {
            t
        };
        c.values.insert(out, t);
    }
    let outputs = g
        .outputs()
        .iter()
        .map(|&id| {
            let &t = c.values.get(&id).ok_or("expected computed output")?;
            if g.value(id).producer().is_none()
                || (t.shape() != surface_shape(g, id, dims(g, id)?) && !tiled.contains_key(&id))
            {
                return Err("cannot expose a tiled output".into());
            }
            Ok(t)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(lower::Plan {
        graph: c.b,
        output_shapes: g
            .outputs()
            .iter()
            .map(|&id| dims(g, id))
            .collect::<nxrt_ep_api::Result<_>>()?,
        inputs,
        outputs,
    })
}
