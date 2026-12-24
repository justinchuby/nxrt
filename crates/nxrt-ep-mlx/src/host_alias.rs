//! A terminal replacement scatter can publish rows into an exclusive
//! alias or a separately certified draft. Neither uses the old rows on
//! the device. All other outputs retain ordinary MLX semantics.
use crate::{
    engine::{NodeDesc, Src, TensorRef, host_output_pointer, read_ctx_input_raw},
    ort_graph::{DimensionMetadata, OrtGraphSnapshot},
    sys::ort,
};
use std::ffi::{CStr, c_char};
use std::sync::OnceLock;

type BoundExtent = unsafe extern "C" fn(*const ort::OrtKernelContext, usize, usize) -> i64;

pub(crate) struct RowWrite {
    input: String,
    output: String,
    slot: String,
    pub(crate) data_index: usize,
    slot_index: usize,
    updates_index: usize,
    output_index: usize,
    dtype: u32,
    shape: [i64; 4],
    updates: [i64; 4],
    positions: Positions,
    slab_bytes: usize,
    row_bytes: usize,
    slabs: usize,
    // Owned by this compile result. Never share a host callback across plans.
    extent: OnceLock<BoundExtent>,
}

/// How the writer selects the start row. An expanded vector must be
/// checked in full. A linear TensorScatter only consumes a start.
enum Positions {
    Scalar,
    BatchStart,
    GatherFirst([i64; 2]),
    ExpandedRows([i64; 2]),
}

impl Positions {
    fn shape(&self) -> &[i64] {
        match self {
            Self::Scalar => &[],
            Self::BatchStart => &[1],
            Self::GatherFirst(shape) | Self::ExpandedRows(shape) => shape,
        }
    }
}

fn literal<const N: usize>(input: &TensorRef, shape: &[i64]) -> Option<[i64; N]> {
    let init = input.init.as_ref()?;
    let bytes = init.owned.as_ref()?;
    if !input.is_constant_initializer()
        || init.dtype != ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
        || init.shape != shape
        || bytes.len() != 8 * N
        || bytes.as_ptr().cast() != init.data
    {
        return None;
    }
    let mut result = [0; N];
    for (v, b) in result.iter_mut().zip(bytes.chunks_exact(8)) {
        *v = i64::from_le_bytes(b.try_into().ok()?);
    }
    Some(result)
}

fn feeds(node: &NodeDesc, input: &TensorRef) -> bool {
    matches!(node.outputs.as_slice(), [out] if !out.external && input.source == Src::Intermediate && input.name == out.name)
}

fn geometry<const N: usize>(graph: &OrtGraphSnapshot, name: &str, dtype: u32) -> Option<[i64; N]> {
    let meta = graph
        .values
        .get(graph.value_by_name.get(name)?)?
        .tensor
        .as_ref()?;
    let shape = meta.shape.as_ref()?;
    if meta.dtype?.to_onnx() as u32 != dtype || shape.len() != N {
        return None;
    }
    let mut sizes = [0; N];
    for (dim, size) in shape.iter().zip(&mut sizes) {
        let DimensionMetadata::Static(n) = dim else {
            return None;
        };
        *size = i64::try_from(*n).ok().filter(|n| *n > 0)?;
    }
    Some(sizes)
}

impl RowWrite {
    /// Only final lowered nodes can authorize a write. No extra consumer,
    /// arithmetic, alternate output, dynamic extent or circular addressing.
    pub(crate) fn compile(nodes: &[NodeDesc], graph: &OrtGraphSnapshot) -> Option<Self> {
        let scatter = nodes.last()?;
        if nodes.len() > 3
            || !matches!(
                scatter.op_type.as_str(),
                "TensorScatter" | "ScatterElements"
            )
            || nodes
                .iter()
                .any(|node| !node.domain.is_empty() || !node.subgraphs.is_empty())
        {
            return None;
        }
        let [data, second, third] = scatter.inputs.as_slice() else {
            return None;
        };
        let [out] = scatter.outputs.as_slice() else {
            return None;
        };
        if !out.external
            || !matches!(
                out.otype,
                ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                    | ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
                    | ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16
            )
        {
            return None;
        }
        let shape = geometry::<4>(graph, &data.name, out.otype)?;
        if geometry::<4>(graph, &out.name, out.otype)? != shape {
            return None;
        }
        let int64 = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        let axis = scatter.ints.get("axis").copied();
        let (slot, patch, positions) = match scatter.op_type.as_str() {
            "TensorScatter"
                if shape[0] == 1
                    && matches!(axis, None | Some(2 | -2))
                    && scatter.strings.get("mode").is_none_or(|m| m == "linear") =>
            {
                match nodes {
                    [_] => (third, second, Positions::BatchStart),
                    [gather, _]
                        if gather.op_type == "Gather"
                            && feeds(gather, third)
                            && gather.ints.get("axis") == Some(&1) =>
                    {
                        let [positions, index] = gather.inputs.as_slice() else {
                            return None;
                        };
                        if literal(index, &[])? != [0] {
                            return None;
                        }
                        (
                            positions,
                            second,
                            Positions::GatherFirst(geometry(graph, &positions.name, int64)?),
                        )
                    }
                    _ => return None,
                }
            }
            "ScatterElements"
                if matches!(axis, Some(2 | -2))
                    && scatter.strings.get("reduction").is_none_or(|r| r == "none") =>
            {
                let [lift, expand, _] = nodes else {
                    return None;
                };
                let [slot, axes] = lift.inputs.as_slice() else {
                    return None;
                };
                let [source, target] = expand.inputs.as_slice() else {
                    return None;
                };
                let patch = geometry::<4>(graph, &third.name, out.otype)?;
                if lift.op_type != "Unsqueeze"
                    || expand.op_type != "Expand"
                    || !feeds(lift, source)
                    || !feeds(expand, second)
                    || literal(target, &[4])? != patch
                {
                    return None;
                }
                let positions = if patch[2] == 1 && literal(axes, &[4]) == Some([0, 1, 2, 3]) {
                    Positions::Scalar
                } else if shape[0] == 1 && literal(axes, &[2]) == Some([1, 3]) {
                    Positions::ExpandedRows(geometry(graph, &slot.name, int64)?)
                } else {
                    return None;
                };
                (slot, third, positions)
            }
            _ => return None,
        };
        if [data, slot, patch]
            .iter()
            .any(|r| r.source != Src::CtxInput || r.constant)
            || data.ctx_index == slot.ctx_index
            || data.ctx_index == patch.ctx_index
            || patch.ctx_index == slot.ctx_index
        {
            return None;
        }
        let updates = geometry::<4>(graph, &patch.name, out.otype)?;
        match positions {
            Positions::Scalar => {
                geometry::<0>(graph, &slot.name, int64)?;
            }
            Positions::BatchStart => {
                if geometry::<1>(graph, &slot.name, int64)? != [1] {
                    return None;
                }
            }
            Positions::ExpandedRows(dims) | Positions::GatherFirst(dims) => {
                if dims != [1, updates[2]] {
                    return None;
                }
            }
        }
        let mut expected = shape;
        expected[2] = updates[2];
        if updates != expected || updates[2] > shape[2] || u32::try_from(updates[2]).is_err() {
            return None;
        }
        let item = if out.otype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT {
            4
        } else {
            2
        };
        let row_bytes = (shape[3] as usize).checked_mul(item)?;
        let slab_bytes = (shape[2] as usize).checked_mul(row_bytes)?;
        let slabs = (shape[0] as usize).checked_mul(shape[1] as usize)?;
        isize::try_from(slabs.checked_mul(slab_bytes)?).ok()?;
        Some(Self {
            input: data.name.clone(),
            output: out.name.clone(),
            slot: slot.name.clone(),
            data_index: data.ctx_index,
            slot_index: slot.ctx_index,
            updates_index: patch.ctx_index,
            output_index: out.ctx_index,
            dtype: out.otype,
            shape,
            updates,
            positions,
            slab_bytes,
            row_bytes,
            slabs,
            extent: OnceLock::new(),
        })
    }

    fn matches_ports(&self, names: [&[u8]; 3]) -> bool {
        names
            == [
                self.input.as_bytes(),
                self.output.as_bytes(),
                self.slot.as_bytes(),
            ]
    }

    /// The retained API takes a complete batch-one FP16 draft with one
    /// position per update. A start scalar alone cannot prove that contract.
    fn retained_rows(&self, extent: BoundExtent) -> u32 {
        if self.dtype != ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
            || self.shape[0] != 1
            || self.updates[2] >= self.shape[2]
            || !matches!(
                self.positions,
                Positions::GatherFirst(_) | Positions::ExpandedRows(_)
            )
            || !std::ptr::fn_addr_eq(*self.extent.get_or_init(|| extent), extent)
        {
            return 0;
        }
        self.updates[2] as u32
    }

    /// Only a distinct full destination may use ordinary MLX execution.
    /// Compact and aliased writes validate all loans before publication.
    ///
    /// # Safety
    /// The Native Host context must supply the live dense input and writable
    /// output ranges of this compiled partition for the duration of Compute.
    pub(crate) unsafe fn publish(
        &self,
        api: *const ort::OrtApi,
        ctx: *mut ort::OrtKernelContext,
        resources: &crate::resources::OperationResources,
    ) -> Result<bool, String> {
        let (past, dims, dtype) = read_ctx_input_raw(api, ctx, self.data_index)?;
        if dims != self.shape || dtype != self.dtype {
            return Err(format!(
                "MLX scatter '{}' expected {:?} dtype {}, got {dims:?} dtype {dtype}. Rebuild this fixed region for the new input.",
                self.input, self.shape, self.dtype
            ));
        }
        let history_bytes = self.slabs * self.slab_bytes;
        let run = self.row_bytes * self.updates[2] as usize;
        // SAFETY: only the matching Native host may install this callback.
        // It receives its live context during this Compute invocation only.
        let extent = self
            .extent
            .get()
            .map_or(-1, |query| unsafe { query(ctx, self.output_index, 2) });
        let compact = extent == self.updates[2] && extent < self.shape[2];
        let (output_shape, bytes) = if compact {
            resources.require_original_input(self.data_index, past, history_bytes)?;
            (&self.updates, self.slabs * run)
        } else if extent == -1 || extent == self.shape[2] {
            (&self.shape, history_bytes)
        } else {
            return Err(format!(
                "MLX compact KV '{}' requires {} draft rows, got {extent}. Bind the exact draft or a full output",
                self.output, self.updates[2]
            ));
        };
        let dst =
            host_output_pointer(api, ctx, self.output_index, output_shape, bytes)?.cast::<u8>();
        let overlap = |p: usize, n: usize| {
            p < (dst as usize).saturating_add(bytes) && (dst as usize) < p.saturating_add(n)
        };
        if compact || !std::ptr::eq(past.cast::<u8>(), dst) {
            if overlap(past as usize, history_bytes) {
                return Err("MLX scatter output overlaps history. Bind a separate draft or an exact full alias.".into());
            }
            if !compact {
                return Ok(false);
            }
        }
        let (position, shape, ty) = read_ctx_input_raw(api, ctx, self.slot_index)?;
        let slot_shape = self.positions.shape();
        if shape != slot_shape || ty != ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 {
            return Err(format!(
                "MLX scatter '{}' requires INT64 shape {slot_shape:?}, got {shape:?} dtype {ty}",
                self.slot
            ));
        }
        // SAFETY: the verified Host tensor contains at least one live i64.
        let slot = unsafe { position.cast::<i64>().read_unaligned() };
        let limit = self.shape[2] - self.updates[2];
        if !(0..=limit).contains(&slot) {
            let op = match self.positions {
                Positions::Scalar | Positions::ExpandedRows(_) => "ScatterElements",
                Positions::BatchStart | Positions::GatherFirst(_) => "TensorScatter",
            };
            return Err(format!(
                "MLX {op} '{}' position {slot} would write outside the certified interval. Supply a start in 0..={limit}.",
                self.slot
            ));
        }
        if compact || matches!(self.positions, Positions::ExpandedRows(_)) {
            for row in 1..self.updates[2] {
                // SAFETY: the live INT64 shape is exactly [1, updates[2]].
                let next = unsafe { position.cast::<i64>().add(row as usize).read_unaligned() };
                if next != slot + row {
                    return Err(format!(
                        "MLX scatter '{}' requires contiguous positions for a bounded write. Expected {} at row {row}, got {next}. Supply independent output storage for arbitrary indices.",
                        self.slot,
                        slot + row
                    ));
                }
            }
        }
        let (src, dims, ty) = read_ctx_input_raw(api, ctx, self.updates_index)?;
        if dims != self.updates || ty != self.dtype {
            return Err(format!(
                "MLX scatter '{}' requires updates {:?} dtype {}, got {dims:?} dtype {ty}",
                self.output, self.updates, self.dtype
            ));
        }
        let src = src.cast::<u8>();
        if overlap(src as usize, self.slabs * run)
            || overlap(
                position as usize,
                slot_shape.last().copied().unwrap_or(1) as usize * 8,
            )
        {
            return Err("MLX scatter update or slot overlaps writable state. Supply independent read-only inputs.".into());
        }
        let tr = crate::trace::tracer();
        let start = tr.active().then(std::time::Instant::now);
        // SAFETY: all ranges are dense, live and disjoint. A compact
        // candidate has exactly the layout of the updates. Full aliases
        // retain the original per-head stride and checked start.
        if compact {
            unsafe { std::ptr::copy_nonoverlapping(src, dst, bytes) };
        } else {
            let offset = self.row_bytes * slot as usize;
            for i in 0..self.slabs {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(i * run),
                        dst.add(i * self.slab_bytes + offset),
                        run,
                    );
                }
            }
        }
        if let Some(start) = start {
            tr.record_row_write((self.slabs * run) as u64, start.elapsed(), compact);
        }
        Ok(true)
    }
}

/// # Safety
/// The caller must provide a live Compile result and valid, borrowed,
/// NUL-terminated names as specified in nxrt_host_alias.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_query_host_alias_v1(
    info: *const ort::OrtNodeComputeInfo,
    input: *const c_char,
    output: *const c_char,
    slot: *const c_char,
    axis: u32,
    rows: u32,
) -> i32 {
    std::panic::catch_unwind(|| {
        if axis != 2 || rows == 0 || input.is_null() || output.is_null() || slot.is_null() {
            return 0;
        }
        // SAFETY: the host keeps the compute owner and all three names live.
        let names = [input, output, slot].map(|ptr| unsafe { CStr::from_ptr(ptr) }.to_bytes());
        unsafe {
            crate::runtime::with_compiled_plan(info, |plan| {
                i32::from(plan.row_write.as_ref().is_some_and(|write| {
                    i64::from(rows) == write.updates[2] && write.matches_ports(names)
                }))
            })
        }
        .unwrap_or(0)
    })
    .unwrap_or(0)
}

/// # Safety
/// The live Compile result, names and host callback must satisfy
/// nxrt_host_kv_tail.h. The callback stays valid for this plan's lifetime.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_query_host_retained_kv_tail_v1(
    info: *const ort::OrtNodeComputeInfo,
    input: *const c_char,
    output: *const c_char,
    positions: *const c_char,
    extent: Option<BoundExtent>,
) -> u32 {
    std::panic::catch_unwind(|| {
        let Some(extent) = extent else { return 0 };
        if input.is_null() || output.is_null() || positions.is_null() {
            return 0;
        }
        // SAFETY: the host lends the three names and live compile result.
        let names = [input, output, positions].map(|ptr| unsafe { CStr::from_ptr(ptr) }.to_bytes());
        unsafe {
            crate::runtime::with_compiled_plan(info, |plan| {
                plan.row_write
                    .as_ref()
                    .filter(|write| write.matches_ports(names))
                    .map_or(0, |write| write.retained_rows(extent))
            })
        }
        .unwrap_or(0)
    })
    .unwrap_or(0)
}
