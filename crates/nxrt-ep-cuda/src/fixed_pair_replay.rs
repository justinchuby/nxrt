//! Configured Native replay for a closed FP16 TensorScatter pair.

use std::{
    ffi::c_void,
    num::NonZeroUsize,
    sync::{Arc, LazyLock},
};

use cudarc::driver::{LaunchConfig, PushKernelArg, sys::CUdeviceptr};
use nxrt_ep_api::registry::{KernelSpec, select_typed, select_typed_node};
use nxrt_ep_api::{
    DevicePtr, DevicePtrMut, EpError, Kernel, OutputMetadata, Result, TensorMetadata, TensorMut,
    TensorView, WorkspaceView,
    device_recording::{DeviceRecording, DeviceRecordingKernel, ReplaySubmission},
};
use nxrt_ir::{
    Attribute, DataType, DeviceId, Dim, Graph, Node, ValueId, WeightRef,
    compute_contiguous_strides,
    graph_rewrite::{self, ClosedReplacement, OptimizationPass, PassContext},
    pattern::{BoundaryPolicy, MatchBudgetScope, MatchOptions, MatchSession, Pattern},
};
use nxrt_memory_api::{MemoryRole, ProviderContextIdentity};

use crate::{
    error::driver_err,
    kernels::standard_attention::{
        StandardAttentionKernel, supports_recorded_external_prefill,
        supports_recorded_external_singleton_flash,
    },
    runtime::{CudaRecordedGraph, CudaRuntime, NativeDeviceAllocation, cuptr},
};

const OP: &str = "FixedPairRecordedAttention";
const INPUTS: usize = 7;
const ZERO: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    ByQueryShape,
    SingletonFlash,
    TransitionFlash,
}

/// Native compile-only dtype admission for the recorded pair.
/// The descriptor does not grant graph ownership or install a kernel factory.
#[cfg(feature = "cuda")]
pub(crate) fn profile_descriptor(
    configured_native: bool,
    fixed_pair_replay: bool,
) -> Option<nxrt_ep_plugin::ep::KernelRegistryEntry> {
    if !configured_native || !fixed_pair_replay {
        return None;
    }
    use DataType::{Float16, Float32, Int64};
    Some(nxrt_ep_plugin::ep::KernelRegistryEntry {
        op_type: OP,
        domain: crate::CUDA_DOMAIN,
        since_version: 1,
        end_version: 1,
        supported_dtypes: &[],
        input_dtype_constraints: &[
            (0, &[Float16]),
            (1, &[Float16]),
            (2, &[Float16]),
            (3, &[Float16]),
            (4, &[Float32]),
            (5, &[Int64]),
            (6, &[Int64]),
        ],
        output_dtype_constraints: &[(0, &[Float16]), (1, &[Float16]), (2, &[Float32])],
    })
}

static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        "(pk, pv, uk, uv, q, positions, zero, first, limit, step, axes) => {
        start = Gather(positions, zero)
        nk = TensorScatter(pk, uk, start)
        nv = TensorScatter(pv, uv, start)
        k = Cast(nk)
        v = Cast(nv)
        cols = Range(first, limit, step)
        rows = Unsqueeze(positions, axes)
        mask = LessOrEqual(cols, rows)
        y = Attention(q, k, v, mask)
        return nk, nv, y
    }",
    )
    .expect("fixed CUDA retained pattern is valid")
});

#[derive(Clone, Copy)]
struct Geometry {
    heads: usize,
    query_heads: usize,
    query_rows: usize,
    capacity: usize,
    width: usize,
}

impl Geometry {
    fn cache(self) -> [usize; 4] {
        [1, self.heads, self.capacity, self.width]
    }
    fn update(self) -> [usize; 4] {
        [1, self.heads, self.query_rows, self.width]
    }
    fn query(self) -> [usize; 4] {
        [1, self.query_heads, self.query_rows, self.width]
    }
    fn positions(self) -> [usize; 2] {
        [1, self.query_rows]
    }
    fn mask(self) -> [usize; 4] {
        [1, 1, self.query_rows, self.capacity]
    }
}

// The profile and recorded CUDA graph belong to the current device. Only
// the append, position mask and widened attention semantics cross the wire.
nxrt_ir::define_operator!(Pair, crate::CUDA_DOMAIN, OP,1,
    inputs [pk,pv,uk,uv,q,pos,zero],optional [],outputs [nk,nv,y],optional [],attributes []);

pub(crate) struct CheckedPair<'g> {
    node: &'g Node,
    geometry: Geometry,
    query_dim: Dim,
}

fn exact(graph: &Graph, id: ValueId, dtype: DataType, shape: &[usize]) -> bool {
    let value = graph.value(id);
    value.dtype() == dtype
        && value
            .tensor_shape()
            .and_then(|s| nxrt_ir::as_static_shape(s))
            .as_deref()
            == Some(shape)
}
fn query_shape(
    graph: &Graph,
    query_dim: Dim,
    id: ValueId,
    dtype: DataType,
    shape: &[usize],
    axis: usize,
) -> bool {
    if matches!(query_dim, Dim::Static(_)) {
        return exact(graph, id, dtype, shape);
    }
    let value = graph.value(id);
    value.dtype() == dtype
        && value.tensor_shape().is_some_and(|actual| {
            actual
                .iter()
                .copied()
                .eq(shape.iter().enumerate().map(|(i, &extent)| {
                    if i == axis {
                        query_dim
                    } else {
                        Dim::Static(extent)
                    }
                }))
        })
}

impl<'g> nxrt_ir::operator::Operator<'g> for CheckedPair<'g> {
    fn decode(graph: &'g Graph, node: &'g Node) -> Option<Self> {
        let Pair {
            pk,
            pv,
            uk,
            uv,
            q,
            pos,
            zero,
            nk,
            nv,
            y,
        } = Pair::decode(graph, node)?;
        // Slot six stays a governed initializer. Its *value* is checked by
        // the adapter before upload via owned_i64_zero_input.
        let input = [pk, pv, uk, uv, q, pos, zero];
        let output = [nk, nv, y];
        if graph.inputs().len() != 6
            || graph.outputs().len() != 3
            || input
                .iter()
                .chain(&output)
                .any(|&id| graph.try_value(id).is_none())
            || output
                .iter()
                .enumerate()
                .any(|(i, v)| input.contains(v) || output[..i].contains(v))
            || input[..6].iter().any(|id| !graph.inputs().contains(id))
            || input
                .iter()
                .enumerate()
                .any(|(i, v)| input[..i].contains(v))
            || output.iter().any(|id| !graph.outputs().contains(id))
            || graph.inputs().contains(&zero)
            || !graph.is_constant_initializer(zero)
        {
            return None;
        }
        let static_shape = |id| {
            graph
                .value(id)
                .tensor_shape()
                .and_then(|shape| nxrt_ir::as_static_shape(shape))
        };
        let Some([1, heads, capacity, width]) =
            static_shape(pk).and_then(|s| <[_; 4]>::try_from(s).ok())
        else {
            return None;
        };
        let Some(
            &[
                Dim::Static(1),
                Dim::Static(query_heads),
                query_dim,
                Dim::Static(q_width),
            ],
        ) = graph.value(q).tensor_shape().map(Vec::as_slice)
        else {
            return None;
        };
        // The dynamic profile records both lengths. Validate all endpoints
        // against the ceiling here and each live width in transition_geometry.
        let query_rows = match query_dim {
            Dim::Symbolic(_) => 2,
            Dim::Static(rows) => rows,
        };
        if heads == 0
            || query_heads == 0
            || !query_heads.is_multiple_of(heads)
            || capacity == 0
            || query_rows == 0
            || query_rows > capacity
            || query_rows.checked_mul(capacity).is_none()
            || width == 0
            || width != q_width
            || heads
                .checked_mul(capacity)?
                .checked_mul(width)?
                .checked_mul(2)?
                > isize::MAX as usize
            || query_heads
                .checked_mul(query_rows)?
                .checked_mul(width)?
                .checked_mul(4)?
                > isize::MAX as usize
        {
            return None;
        }
        let geometry = Geometry {
            heads,
            query_heads,
            query_rows,
            capacity,
            width,
        };
        let f16 = DataType::Float16;
        let f32 = DataType::Float32;
        if [pk, pv, output[0], output[1]]
            .into_iter()
            .any(|id| !exact(graph, id, f16, &geometry.cache()))
            || [uk, uv]
                .into_iter()
                .any(|id| !query_shape(graph, query_dim, id, f16, &geometry.update(), 2))
            || [q, output[2]]
                .into_iter()
                .any(|id| !query_shape(graph, query_dim, id, f32, &geometry.query(), 2))
            || !query_shape(
                graph,
                query_dim,
                pos,
                DataType::Int64,
                &geometry.positions(),
                1,
            )
            || !exact(graph, zero, DataType::Int64, &[])
        {
            return None;
        }

        Some(Self {
            node,
            geometry,
            query_dim,
        })
    }
}

impl KernelSpec for Profile {
    type Op<'g> = CheckedPair<'g>;
    type Context = Graph;
    fn admits(&self, pair: &CheckedPair<'_>, graph: &Graph) -> bool {
        if !nxrt_ir::LayoutConstraint::Contiguous.accepts_ports(graph, pair.node) {
            return false;
        }
        let Geometry {
            query_heads,
            query_rows,
            width,
            ..
        } = pair.geometry;
        if matches!(pair.query_dim, Dim::Symbolic(_)) != (*self == Profile::TransitionFlash) {
            return false;
        }
        match self {
            Profile::ByQueryShape => {
                query_rows == 1
                    || supports_recorded_external_prefill(query_heads, query_rows, width)
            }
            Profile::SingletonFlash => {
                query_rows == 1 && supports_recorded_external_singleton_flash(query_heads, width)
            }
            Profile::TransitionFlash => {
                supports_recorded_external_prefill(query_heads, 2, width)
                    && supports_recorded_external_singleton_flash(query_heads, width)
            }
        }
    }
}

fn selected(graph: &Graph, node: &Node, profile: Profile) -> Option<Geometry> {
    if graph.num_nodes() != 1
        || !graph.subgraphs().is_empty()
        || graph.opset_import(crate::CUDA_DOMAIN) != Some(1)
        || !std::ptr::eq(graph.try_node(node.id())?, node)
    {
        return None;
    }
    Some(
        select_typed(&[profile], graph, node.id(), graph)?
            .op
            .geometry,
    )
}

pub(crate) struct Fuse(pub(crate) Profile);

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "CudaFixedPairRecordedAttention"
    }
    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        Ok(())
    }

    fn closed_replacements(&self, graph: &Graph) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
        // This profile records one closed partition, not regions of a larger
        // model. In particular neither widened cache may escape the partition.
        if graph.num_nodes() != 9 || graph.inputs().len() != 6 || graph.outputs().len() != 3 {
            return Ok(vec![]);
        }
        let matcher = MatchSession::new(graph)?;
        let options = MatchOptions {
            boundary: BoundaryPolicy::OrtBoundary,
            budget_scope: MatchBudgetScope::Root,
            ..Default::default()
        };
        for matched in matcher.find_matches(&PATTERN, options)? {
            if matched.nodes().len() != graph.num_nodes()
                || matched.nodes().iter().any(|id| {
                    let node = graph.node(*id);
                    node.has_runtime_artifact()
                        || !node.overload.is_empty()
                        || graph.effective_opset(node) != Some(29)
                })
            {
                continue;
            }
            let val = |name| {
                matched
                    .value(name)
                    .map(|v| v.expect("fixed named operand").id())
            };
            let [pk, pv, uk, uv, q, pos, zero] = [
                val("pk")?,
                val("pv")?,
                val("uk")?,
                val("uv")?,
                val("q")?,
                val("positions")?,
                val("zero")?,
            ];
            let output = [val("nk")?, val("nv")?, val("y")?];
            let [nk, nv, y] = output;
            let mut replacement = Pair {
                pk,
                pv,
                uk,
                uv,
                q,
                pos,
                zero,
                nk,
                nv,
                y,
            }
            .into_node();
            let Some(selected) =
                select_typed_node(&[self.0], graph, &replacement, graph).map(|k| k.op)
            else {
                continue;
            };
            let CheckedPair {
                geometry,
                query_dim,
                ..
            } = selected;
            let Geometry {
                capacity,
                query_rows,
                ..
            } = geometry;
            let f32 = DataType::Float32;
            let producer = |id| graph.node(graph.value(id).producer().expect("matched operator"));
            let attrs = |node: &Node, list: &[(&str, i64)]| {
                node.attributes.len() == list.len()
                    && list
                        .iter()
                        .all(|&(key, v)| node.attr(key).and_then(Attribute::as_int) == Some(v))
            };
            let y = producer(output[2]);
            let k = val("k")?;
            let v = val("v")?;
            let start = val("start")?;
            let cols = val("cols")?;
            let rows = val("rows")?;
            let mask = val("mask")?;
            // These intermediates disappear from the wire call, so check
            // their layouts here in addition to the retained profile ports.
            if [start, cols, rows, mask, k, v]
                .into_iter()
                .any(|id| !nxrt_ir::LayoutConstraint::Contiguous.accepts_value(graph.value(id)))
                || !exact(graph, start, DataType::Int64, &[1])
                || !exact(graph, cols, DataType::Int64, &[capacity])
                || !query_shape(
                    graph,
                    query_dim,
                    rows,
                    DataType::Int64,
                    &[1, 1, query_rows, 1],
                    2,
                )
                || !query_shape(graph, query_dim, mask, DataType::Bool, &geometry.mask(), 2)
                || !attrs(producer(start), &[("axis", 1)])
                || (!y.attributes.is_empty() && !attrs(y, &[("is_causal", 0)]))
                || !producer(mask).attributes.is_empty()
                || !producer(rows).attributes.is_empty()
                || !producer(cols).attributes.is_empty()
                || [k, v].into_iter().any(|id| {
                    !attrs(producer(id), &[("to", i64::from(f32.to_onnx()))])
                        || !exact(graph, id, f32, &geometry.cache())
                })
                || output[..2].iter().any(|&id| {
                    let node = producer(id);
                    node.attributes.len() != 2
                        || node.attr("axis").and_then(Attribute::as_int) != Some(2)
                        || node.attr("mode").and_then(Attribute::as_str) != Some("linear")
                })
                || graph.uses(output[0]) != [(producer(k).id(), 0)]
                || graph.uses(output[1]) != [(producer(v).id(), 0)]
            {
                continue;
            }
            let literal = |id, shape: &[usize], expected: &[i64]| {
                graph.is_constant_initializer(id)
                    && matches!(graph.initializer(id), Some(WeightRef::Inline(t))
                        if t.dtype == DataType::Int64 && t.dims == shape
                            && nxrt_ir::read_vec_le::<i64>(t.data.as_slice()).is_ok_and(|v| v == expected))
            };
            let Ok(cap) = i64::try_from(capacity) else {
                continue;
            };
            if !literal(val("first")?, &[], &[0])
                || !literal(val("limit")?, &[], &[cap])
                || !literal(val("step")?, &[], &[1])
                || !literal(val("axes")?, &[2], &[1, 3])
            {
                continue;
            }
            replacement.set_id(y.id());
            return Ok(vec![ClosedReplacement {
                source_nodes: matched.nodes().to_vec(),
                replacement,
            }]);
        }
        Ok(vec![])
    }
}

pub(crate) fn claims(graph: &Graph, node: &Node, profile: Profile) -> bool {
    selected(graph, node, profile).is_some()
}

pub(crate) fn kernel(
    graph: &Graph,
    node: &Node,
    profile: Profile,
    runtime: Arc<CudaRuntime>,
    context: ProviderContextIdentity,
) -> Result<Box<dyn Kernel>> {
    let geometry = selected(graph, node, profile)
        .ok_or_else(|| refuse("invalid fixed pair signature or unsupported device profile"))?;
    Ok(Box::new(FixedKernel {
        attention: StandardAttentionKernel::new_recorded_external(
            runtime.clone(),
            profile == Profile::SingletonFlash,
        ),
        transition_singleton: (profile == Profile::TransitionFlash)
            .then(|| StandardAttentionKernel::new_recorded_external(runtime.clone(), true)),
        runtime,
        context,
        geometry,
    }))
}

fn refuse(s: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("CUDA fixed pair recording: {s}"))
}

struct FixedKernel {
    runtime: Arc<CudaRuntime>,
    context: ProviderContextIdentity,
    geometry: Geometry,
    attention: StandardAttentionKernel,
    transition_singleton: Option<StandardAttentionKernel>,
}

fn transition_geometry(ceiling: Geometry, inputs: &[TensorMetadata<'_>]) -> Result<Geometry> {
    let rows = match inputs.get(5) {
        Some(positions) if positions.present && positions.dtype == DataType::Int64 => {
            match positions.shape {
                &[1, rows @ (1 | 2)] => rows,
                _ => {
                    return Err(refuse(format!(
                        "transition positions must bind one or two rows, got {:?}; use a supported Q=1 or Q=2 width",
                        positions.shape
                    )));
                }
            }
        }
        _ => {
            return Err(refuse(
                "transition requires the compiled INT64 positions operand",
            ));
        }
    };
    let g = Geometry {
        query_rows: rows,
        ..ceiling
    };
    for (slot, dtype, shape) in [
        (2, DataType::Float16, g.update()),
        (3, DataType::Float16, g.update()),
        (4, DataType::Float32, g.query()),
    ] {
        if !inputs
            .get(slot)
            .is_some_and(|input| input.present && input.dtype == dtype && input.shape == shape)
        {
            return Err(refuse(format!(
                "transition input {slot} does not match the compiled {rows}-row geometry {shape:?}"
            )));
        }
    }
    Ok(g)
}

fn output_shapes(g: Geometry) -> Vec<Vec<usize>> {
    vec![g.cache().to_vec(), g.cache().to_vec(), g.query().to_vec()]
}

impl Kernel for FixedKernel {
    fn execute(&self, _: &[TensorView<'_>], _: &mut [TensorMut<'_>]) -> Result<()> {
        Err(refuse(
            "requires a certified retained Device submission; use ordinary CUDA for eager execution",
        ))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        Some(self)
    }

    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let g = if self.transition_singleton.is_some() {
            transition_geometry(self.geometry, inputs)?
        } else {
            self.geometry
        };
        Ok(Some(output_shapes(g)))
    }
}

impl DeviceRecordingKernel for FixedKernel {
    fn owned_i64_zero_input(&self) -> Option<usize> {
        Some(ZERO)
    }

    fn begin_recording(&self, stream: NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        if stream.get() != self.runtime.stream_ptr() as usize {
            return Err(refuse(
                "recording stream is not the selected CUDA factory stream",
            ));
        }
        let make = |geometry| Recording::new(self.runtime.clone(), stream, geometry);
        if self.transition_singleton.is_some() {
            return Ok(Box::new(TransitionRecording {
                stream,
                binding: None,
                ready: None,
                lanes: [
                    make(Geometry {
                        query_rows: 1,
                        ..self.geometry
                    }),
                    make(self.geometry),
                ],
            }));
        }
        Ok(Box::new(make(self.geometry)))
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        use std::any::Any;
        let recorder = recording as &mut dyn Any;
        if let Some(singleton) = &self.transition_singleton {
            let recorder = recorder
                .downcast_mut::<TransitionRecording>()
                .ok_or_else(|| refuse("foreign fixed pair transition recording"))?;
            let inputs: &[TensorView<'_>; INPUTS] = inputs
                .try_into()
                .map_err(|_| refuse("transition needs its seven exact compiled operands"))?;
            let metadata = inputs
                .each_ref()
                .map(|input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()));
            let g = transition_geometry(self.geometry, &metadata)?;
            let lane = g.query_rows - 1;
            let attention = if lane == 0 {
                singleton
            } else {
                &self.attention
            };
            let binding = recorder
                .binding
                .filter(|_| recorder.ready.is_none())
                .ok_or_else(|| refuse("each retained width transition needs a fresh submission"))?;
            let prior_endpoints = recorder.lanes[1 - lane].endpoints;
            // SAFETY: this is the exact current aggregate submission, forwarded
            // to its width-specific recorder on the same Native stream and bank.
            unsafe { recorder.lanes[lane].begin_replay(binding) }?;
            recorder.lanes[lane].record(self, g, attention, prior_endpoints, inputs, outputs)?;
            recorder.ready = Some(lane);
            return Ok(());
        }
        let recorder = recorder
            .downcast_mut::<Recording>()
            .ok_or_else(|| refuse("foreign fixed pair recording"))?;
        recorder.record(self, self.geometry, &self.attention, None, inputs, outputs)
    }
}

/// Native retains this state for one exact predecessor and destination bank.
/// Each admitted width owns its executable and pinned controls until retirement.
struct TransitionRecording {
    stream: NonZeroUsize,
    binding: Option<ReplaySubmission>,
    ready: Option<usize>,
    lanes: [Recording; 2],
}

impl DeviceRecording for TransitionRecording {
    unsafe fn begin_replay(&mut self, binding: ReplaySubmission) -> Result<()> {
        validate_replay_binding(self.stream, self.binding, binding)?;
        self.binding = Some(binding);
        self.ready = None;
        Ok(())
    }

    unsafe fn enqueue(&mut self) -> Result<()> {
        let lane = self
            .ready
            .take()
            .ok_or_else(|| refuse("no validated transition recording to enqueue"))?;
        // SAFETY: record selected this exact lane for the live submission.
        unsafe { self.lanes[lane].enqueue() }
    }
}

struct RetainedResources {
    latch: Arc<NativeDeviceAllocation>,
    #[cfg(all(feature = "cuda", feature = "gpu-tests"))]
    length: CUdeviceptr,
}

struct Recording {
    graph: Option<CudaRecordedGraph>,
    runtime: Arc<CudaRuntime>,
    stream: NonZeroUsize,
    binding: Option<ReplaySubmission>,
    endpoints: Option<[CUdeviceptr; 10]>,
    resources: Option<RetainedResources>,
    ready: bool,
    #[cfg(all(feature = "cuda", feature = "gpu-tests"))]
    audit_owner: Arc<()>,
    #[cfg(all(feature = "cuda", feature = "gpu-tests"))]
    audit_geometry: Geometry,
}

const MODULE: &str = "fixed_pair_recorded_attention";
const SOURCE: &str = r#"
extern "C" __global__ void fixed_pair_append(
    const unsigned short *pk, const unsigned short *pv,
    const unsigned short *uk, const unsigned short *uv, const long long *positions,
    unsigned short *nk, unsigned short *nv, unsigned char *mask, long long *length,
    unsigned int *latch, unsigned long long heads, unsigned long long cap,
    unsigned long long width, unsigned long long rows) {
  const long long pos = rows == 0 || rows > cap ? -1 : positions[0];
  if (pos < 0 || (unsigned long long)pos > cap - rows) {
    if (threadIdx.x == 0) { *length = 0; atomicOr(latch, 1u); }
    return;
  }
  const unsigned long long past = (unsigned long long)pos;
  // Every thread validates the full immutable span before any state write.
  for (unsigned long long row = 1; row < rows; ++row) {
    if (positions[row] != (long long)(past + row)) {
      if (threadIdx.x == 0) { *length = 0; atomicOr(latch, 1u); }
      return;
    }
  }
  const unsigned long long end = past + rows;
  // The recorder proves that BOTH pairs coincide or all ranges are
  // disjoint. Never even visit the old prefix on an append-only loan.
  const unsigned long long begin = pk == nk ? past : 0;
  const unsigned long long live_words = (end - begin) * width;
  if (threadIdx.x == 0) *length = (long long)end;
  for (unsigned long long i = threadIdx.x; i < cap * rows; i += blockDim.x)
    mask[i] = i % cap <= past + i / cap;
  for (unsigned long long i = threadIdx.x; i < heads * live_words; i += blockDim.x) {
    const unsigned long long h = i / live_words, j = begin * width + i % live_words;
    const unsigned long long dst = h * cap * width + j;
    if (j < past * width) {
      nk[dst] = pk[dst];
      nv[dst] = pv[dst];
    } else {
      const unsigned long long src = h * rows * width + j - past * width;
      nk[dst] = uk[src];
      nv[dst] = uv[src];
    }
  }
}
"#;

// Device tokens are addresses in one CUDA context. Check full extents even
// for disjoint starts. Only paired, identical cache intervals can coincide.
fn valid_endpoints(ptrs: &[CUdeviceptr; 10], bytes: &[usize; 10]) -> bool {
    let append = ptrs[0] == ptrs[INPUTS] && ptrs[1] == ptrs[INPUTS + 1];
    let mut ends = [0; 10];
    for (i, &addr) in ptrs.iter().enumerate() {
        let Some(end) = addr.checked_add(bytes[i] as u64) else {
            return false;
        };
        if addr == 0 || end == addr {
            return false;
        }
        ends[i] = end;
        for j in 0..i {
            if append && j < 2 && i == INPUTS + j && end == ends[j] {
                continue;
            }
            if addr < ends[j] && ptrs[j] < end {
                return false;
            }
        }
    }
    true
}

impl Recording {
    fn new(runtime: Arc<CudaRuntime>, stream: NonZeroUsize, _geometry: Geometry) -> Self {
        Self {
            graph: None,
            runtime,
            stream,
            binding: None,
            endpoints: None,
            resources: None,
            ready: false,
            #[cfg(all(feature = "cuda", feature = "gpu-tests"))]
            audit_owner: Arc::new(()),
            #[cfg(all(feature = "cuda", feature = "gpu-tests"))]
            audit_geometry: _geometry,
        }
    }

    fn record(
        &mut self,
        kernel: &FixedKernel,
        g: Geometry,
        attention: &StandardAttentionKernel,
        sibling_endpoints: Option<[CUdeviceptr; 10]>,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        if self.binding.is_none() || self.ready || !Arc::ptr_eq(&self.runtime, &kernel.runtime) {
            return Err(refuse("each exact retained generation must record once"));
        }
        let [_, _, _, _, q, _, _] = inputs else {
            return Err(refuse("expected seven exact compiled inputs"));
        };
        let [nk, nv, y] = outputs else {
            return Err(refuse("expected two cache outputs and Y"));
        };
        let f16 = DataType::Float16;
        let f32 = DataType::Float32;
        let device = q.device;
        if device != DeviceId::cuda(self.runtime.ordinal()) {
            return Err(refuse("query is not on the retained CUDA factory device"));
        }
        let cache = g.cache();
        let update = g.update();
        let query = g.query();
        let positions = g.positions();
        let expected = [
            (f16, &cache[..]),
            (f16, &cache[..]),
            (f16, &update[..]),
            (f16, &update[..]),
            (f32, &query[..]),
            (DataType::Int64, &positions[..]),
            (DataType::Int64, &[][..]),
        ];
        let mut endpoints = [0; 10];
        let mut bytes = [0; 10];
        for (i, (view, (dtype, shape))) in inputs.iter().zip(expected).enumerate() {
            view.validate()?;
            if view.dtype != dtype
                || view.shape != shape
                || !view.is_contiguous()
                || view.device != device
                || view.is_absent()
            {
                return Err(refuse(format!(
                    "input {i} must use its exact dense compiled type, shape and CUDA device"
                )));
            }
            bytes[i] = view.byte_size();
            endpoints[i] = cuptr(view.data_ptr::<c_void>());
        }
        for (i, (view, (dtype, shape))) in [nk, nv, y]
            .into_iter()
            .zip([(f16, &cache[..]), (f16, &cache[..]), (f32, &query[..])])
            .enumerate()
        {
            view.validate()?;
            if view.dtype != dtype
                || view.shape != shape
                || !view.is_contiguous()
                || view.device != device
                || view.is_absent()
            {
                return Err(refuse(format!(
                    "output {i} must use its exact dense compiled type, shape and CUDA device"
                )));
            }
            bytes[i + INPUTS] = view.byte_size();
            endpoints[i + INPUTS] = cuptr(view.data_ptr_mut::<c_void>().cast_const());
        }
        if !valid_endpoints(&endpoints, &bytes) {
            return Err(refuse(
                "retained ranges must be disjoint or bind both K/V pairs exactly in place. Check capacities, offsets and state order",
            ));
        }
        if sibling_endpoints.is_some_and(|prior| prior != endpoints) {
            return Err(refuse(
                "transition widths must share one fixed set of retained physical endpoints",
            ));
        }
        if let Some(prior) = self.endpoints {
            if prior != endpoints || self.graph.is_none() {
                return Err(refuse(
                    "compiled physical endpoints changed within a retained slot",
                ));
            }
            self.ready = true;
            return Ok(());
        }
        let role = MemoryRole::Workspace { step_scoped: false };
        let alloc = |bytes| NativeDeviceAllocation::allocate_shared(&self.runtime, bytes, role);
        let latch = alloc(size_of::<u32>())?;
        let mask_dims = g.mask();
        let mask_size = g.capacity.checked_mul(g.query_rows).ok_or_else(|| {
            refuse("fixed attention mask exceeds addressable size; reduce capacity or query rows")
        })?;
        let mask = alloc(mask_size)?;
        let length = alloc(size_of::<i64>())?;
        let cache_strides = compute_contiguous_strides(&cache)?;
        let bool_shape = if g.query_rows == 1 {
            &mask_dims[3..]
        } else {
            &mask_dims[..]
        };
        let bool_strides = compute_contiguous_strides(bool_shape)?;
        let attention_inputs = [
            *q,
            TensorView::new(
                DevicePtr(endpoints[7] as *const c_void),
                f16,
                &cache,
                &cache_strides,
                device,
            ),
            TensorView::new(
                DevicePtr(endpoints[8] as *const c_void),
                f16,
                &cache,
                &cache_strides,
                device,
            ),
            TensorView::new(
                DevicePtr(mask.ptr() as *const c_void),
                DataType::Bool,
                bool_shape,
                &bool_strides,
                device,
            ),
            TensorView::absent(f16),
            TensorView::absent(f16),
            TensorView::new(
                DevicePtr(length.ptr() as *const c_void),
                DataType::Int64,
                &[1],
                &[1],
                device,
            ),
        ];
        let output = &mut outputs[2..];
        let workspace_bytes = attention
            .composite_workspace_requirement(
                &attention_inputs
                    .each_ref()
                    .map(|view| TensorMetadata::new(view.dtype, view.shape, !view.is_absent())),
                &[OutputMetadata::from_view(&output[0])],
            )?
            .capacity
            .minimum() as usize;
        let workspace = alloc(workspace_bytes)?;
        let work = WorkspaceView::new(
            DevicePtrMut(workspace.ptr() as *mut c_void),
            workspace_bytes,
        );
        attention.prepare_recorded_external(&attention_inputs, output, work)?;
        let function = self
            .runtime
            .nvrtc_function(MODULE, SOURCE, "fixed_pair_append")?;
        let pins = vec![
            NativeDeviceAllocation::device_graph_resource(&mask),
            NativeDeviceAllocation::device_graph_resource(&length),
            workspace.workspace_graph_resource()?,
        ];
        let (latch_ptr, mask_ptr, length_ptr) = (latch.ptr(), mask.ptr(), length.ptr());
        let graph = self
            .runtime
            .record_fixed_pair_graph(&latch, pins, kernel.context, || {
                // SAFETY: the capture pins the exact writable four-byte latch and all
                // private allocations; Native retains the compiled boundary to the fence.
                unsafe {
                    cudarc::driver::result::memset_d8_async(
                        latch_ptr,
                        0,
                        size_of::<u32>(),
                        self.runtime.stream().cu_stream(),
                    )
                }
                .map_err(|error| driver_err("record fixed append latch reset", error))?;
                let (h, c, w, rows) = (
                    g.heads as u64,
                    g.capacity as u64,
                    g.width as u64,
                    g.query_rows as u64,
                );
                let mut launch = self.runtime.stream().launch_builder(&function);
                for slot in [0, 1, 2, 3, 5, 7, 8] {
                    launch.arg(&endpoints[slot]);
                }
                launch
                    .arg(&mask_ptr)
                    .arg(&length_ptr)
                    .arg(&latch_ptr)
                    .arg(&h)
                    .arg(&c)
                    .arg(&w)
                    .arg(&rows);
                // SAFETY: endpoint views and types were checked before capture, and
                // the kernel bounds every load/store by the validated live span.
                unsafe {
                    launch.launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|error| driver_err("record fixed paired cache append", error))?;
                attention.run(&attention_inputs, output, Some(work))
            })?;
        self.graph = Some(graph);
        self.resources = Some(RetainedResources {
            latch,
            #[cfg(all(feature = "cuda", feature = "gpu-tests"))]
            length: length_ptr,
        });
        self.endpoints = Some(endpoints);
        self.ready = true;
        Ok(())
    }
}

fn validate_replay_binding(
    stream: NonZeroUsize,
    prior: Option<ReplaySubmission>,
    binding: ReplaySubmission,
) -> Result<()> {
    if binding.stream != stream.get()
        || prior.is_some_and(|prior| {
            prior.plan != binding.plan
                || prior.slot != binding.slot
                || prior.generation >= binding.generation
        })
    {
        return Err(refuse(
            "retained plan, stream, slot or generation does not match the fixed recorder",
        ));
    }
    Ok(())
}

impl DeviceRecording for Recording {
    unsafe fn begin_replay(&mut self, binding: ReplaySubmission) -> Result<()> {
        validate_replay_binding(self.stream, self.binding, binding)?;
        self.binding = Some(binding);
        self.ready = false;
        Ok(())
    }

    unsafe fn enqueue(&mut self) -> Result<()> {
        let graph = self.graph.as_ref().filter(|_| self.ready).ok_or_else(|| {
            refuse("fixed pair must validate one complete recording before enqueue")
        })?;
        self.ready = false;
        let submitted = graph.replay();
        self.runtime.drain_for_unmap()?;
        submitted?;
        let latch = &self
            .resources
            .as_ref()
            .expect("recorded graph owns its latch")
            .latch;
        let mut flags = [0; size_of::<u32>()];
        // SAFETY: the recording just proved completion on its exact issuing
        // stream and the original latch allocation is still pinned.
        unsafe { self.runtime.dtoh(&mut flags, latch.ptr()) }?;
        if u32::from_ne_bytes(flags) != 0 {
            return Err(refuse(
                "device latch rejected the append; both successors are invalid",
            ));
        }
        #[cfg(all(feature = "cuda", feature = "gpu-tests"))]
        LAST_AUDIT.with_borrow_mut(|audit| {
            *audit = Some(FixedPairAudit {
                owner: Arc::downgrade(&self.audit_owner),
                runtime: Arc::downgrade(&self.runtime),
                geometry: self.audit_geometry,
                binding: self
                    .binding
                    .expect("successful replay has a Native submission"),
                endpoints: self
                    .endpoints
                    .expect("successful replay has fixed endpoints"),
                length: self.resources.as_ref().unwrap().length,
            });
        });
        Ok(())
    }
}

#[cfg(all(feature = "cuda", feature = "gpu-tests"))]
struct FixedPairAudit {
    owner: std::sync::Weak<()>,
    runtime: std::sync::Weak<CudaRuntime>,
    geometry: Geometry,
    binding: ReplaySubmission,
    endpoints: [CUdeviceptr; 10],
    length: CUdeviceptr,
}

#[cfg(all(feature = "cuda", feature = "gpu-tests"))]
thread_local! {
    static LAST_AUDIT: std::cell::RefCell<Option<FixedPairAudit>> = const { std::cell::RefCell::new(None) };
}

/// Test-only identity of the last fenced successor on the submitting thread.
#[cfg(all(feature = "cuda", feature = "gpu-tests"))]
#[unsafe(no_mangle)]
unsafe extern "C" fn nxrt_cuda_test_audit_fixed_pair_binding(output: *mut [u64; 9]) -> u8 {
    if output.is_null() {
        return 0;
    }
    let result = std::panic::catch_unwind(|| {
        LAST_AUDIT.with_borrow(|audit| {
            let audit = audit.as_ref()?;
            let _owner = audit.owner.upgrade()?;
            let ReplaySubmission {
                plan,
                stream,
                slot,
                generation,
            } = audit.binding;
            let ids = [
                plan as u64,
                stream as u64,
                slot,
                generation,
                audit.geometry.query_rows as u64,
                audit.endpoints[0],
                audit.endpoints[1],
                audit.endpoints[7],
                audit.endpoints[8],
            ];
            // SAFETY: the hardware fixture lends one writable identity array.
            unsafe { output.write(ids) };
            Some(())
        })
    });
    u8::from(result.is_ok_and(|value| value.is_some()))
}

/// Test-only inspection of initialized prefixes outside the recorded graph.
/// The test holds its live Native replay and calls on the submitting thread.
#[cfg(all(feature = "cuda", feature = "gpu-tests"))]
#[unsafe(no_mangle)]
unsafe extern "C" fn nxrt_cuda_test_audit_fixed_pair(
    live: usize,
    output: *mut u8,
    bytes: usize,
    check_tail: u8,
) -> u8 {
    if output.is_null() || live == 0 {
        return 0;
    }
    let result = std::panic::catch_unwind(|| {
        LAST_AUDIT.with_borrow(|audit| -> Option<()> {
            let audit = audit.as_ref()?;
            let _owner = audit.owner.upgrade()?;
            let runtime = audit.runtime.upgrade()?;
            let g = audit.geometry;
            if live > g.capacity || bytes != 2 * g.heads * live * g.width * 2 {
                return None;
            }
            // SAFETY: the test lends `bytes` writable bytes and retains the replay
            // owning all six boundary endpoints until the inspection returns.
            let dst = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
            let mut length = [0; 8];
            unsafe { runtime.dtoh(&mut length, audit.length) }.ok()?;
            if i64::from_ne_bytes(length) != live as i64 {
                return None;
            }
            let poison = [0x00, 0x7e].repeat(g.width);
            let mut tail = vec![0; poison.len()];
            for side in 0..2 {
                for h in 0..g.heads {
                    let begin = (side * g.heads + h) * live * g.width * 2;
                    let base = (h * g.capacity * g.width * 2) as u64;
                    let last = base + ((g.capacity - 1) * g.width * 2) as u64;
                    unsafe {
                        runtime
                            .dtoh(
                                &mut dst[begin..begin + live * g.width * 2],
                                audit.endpoints[7 + side] + base,
                            )
                            .ok()?;
                        if check_tail != 0 && live < g.capacity {
                            runtime
                                .dtoh(&mut tail, audit.endpoints[7 + side] + last)
                                .ok()?;
                            if tail != poison {
                                return None;
                            }
                        }
                        if live < g.capacity {
                            // Only poison an inactive row outside the current prefix.
                            runtime.htod(&poison, audit.endpoints[side] + last).ok()?;
                        }
                    }
                }
            }
            Some(())
        })
    });
    u8::from(result.is_ok_and(|result| result.is_some()))
}

#[repr(C)]
#[cfg(feature = "cuda")]
pub(crate) struct FixedRoute {
    key_update: usize,
    value_update: usize,
    query: usize,
    pub(crate) positions: usize,
    output: usize,
}

#[cfg(feature = "cuda")]
pub(crate) fn query_fixed_route(
    compiled: &nxrt_ep_plugin::compute::ExportedComputeInfo,
    requested: &[nxrt_ep_api::device_recording::ReplayStatePair],
) -> Option<FixedRoute> {
    let [entry] = compiled.entries.as_slice() else {
        return None;
    };
    if !entry.kernel.as_any().is::<FixedKernel>() {
        return None;
    }
    fixed_route_from_compiled(compiled, requested)
}

#[cfg(feature = "cuda")]
fn fixed_route_from_compiled(
    compiled: &nxrt_ep_plugin::compute::ExportedComputeInfo,
    requested: &[nxrt_ep_api::device_recording::ReplayStatePair],
) -> Option<FixedRoute> {
    use nxrt_ep_api::device_recording::ReplayStatePair;
    if compiled.replay_scratch_count() != Some(0) {
        return None;
    }
    let (pk, nk) = compiled.replay_boundary_pair(0, 0, 0)?;
    let (pv, nv) = compiled.replay_boundary_pair(0, 1, 1)?;
    if requested
        != [
            ReplayStatePair {
                past: pk,
                present: nk,
            },
            ReplayStatePair {
                past: pv,
                present: nv,
            },
        ]
    {
        return None;
    }
    let (key_update, output) = compiled.replay_boundary_pair(0, 2, 2)?;
    let (value_update, _) = compiled.replay_boundary_pair(0, 3, 2)?;
    let (query, _) = compiled.replay_boundary_pair(0, 4, 2)?;
    let (positions, _) = compiled.replay_boundary_pair(0, 5, 2)?;
    Some(FixedRoute {
        key_update,
        value_update,
        query,
        positions,
        output,
    })
}

#[cfg(test)]
fn reload(mut graph: Graph, profile: Profile) -> Graph {
    let bytes = {
        #[cfg(not(feature = "fusion-ablation"))]
        let mut proposals = Fuse(profile).closed_replacements(&graph).unwrap();
        #[cfg(feature = "fusion-ablation")]
        let mut proposals = {
            use crate::fusion::Rules;
            let rule = Rules::CudaFixedPairRecordedAttention;
            let policy = nxrt_optimizer::ablation::Ablation::default()
                .observed()
                .with_registry(Rules::RULES)
                .without_exact([rule.clone()]);
            let mut passes: Vec<Box<dyn OptimizationPass>> = vec![Box::new(Fuse(profile))];
            policy.register(&mut passes);
            assert_eq!(passes.len(), 1);
            let candidates = passes[0].closed_replacements(&graph).unwrap();
            let counts = &policy.snapshot()[&rule];
            // A closed proposal is not evidence of a committed device launch.
            assert_eq!(
                (counts.proposals, counts.changed, counts.skipped),
                (1, 0, 0)
            );
            candidates
        };
        assert_eq!(proposals.len(), 1);
        let proposal = proposals.pop().unwrap();
        let node = proposal.replacement;
        assert!(!node.has_runtime_artifact());
        let id = node.id();
        let zero = node.inputs()[ZERO].unwrap();
        graph.ensure_opset_import(crate::CUDA_DOMAIN, 1);
        graph.replace_node(id, node);
        for old in proposal
            .source_nodes
            .into_iter()
            .rev()
            .filter(|&old| old != id)
        {
            graph.remove_node(old);
        }
        graph.retain_initializers(|&v, _| v == zero);
        graph.validate().unwrap();
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph)).unwrap()
    };
    drop(graph);
    nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap()
}

#[cfg(test)]
#[path = "../../../tests/fixtures/cuda_fixed_pair_source.rs"]
mod source;

#[cfg(all(test, feature = "cuda"))]
mod adapter_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::TensorData;

    #[test]
    fn retained_ranges_accept_only_complete_pair_identity_or_disjoint_storage() {
        let separate = std::array::from_fn(|i| 100 + 16 * i as u64);
        let bytes = [16; 10];
        assert!(valid_endpoints(&separate, &bytes));
        let mut endpoints = separate;
        endpoints[7] = separate[0];
        assert!(!valid_endpoints(&endpoints, &bytes));
        endpoints[8] = separate[1];
        assert!(valid_endpoints(&endpoints, &bytes));
        let mut short = bytes;
        short[7] -= 1;
        assert!(!valid_endpoints(&endpoints, &short));
        for (index, address) in [
            (0, 0),
            (7, 101),
            (8, 100),
            (3, 115),
            (9, 118),
            (4, u64::MAX),
        ] {
            let mut shifted = endpoints;
            shifted[index] = address;
            assert!(!valid_endpoints(&shifted, &bytes));
        }
    }

    #[test]
    fn recorded_profiles_select_from_wire_and_recheck_ports() {
        use Profile::*;
        for (g, profile, expected) in [
            (
                source::authored(0, false),
                ByQueryShape,
                [true, true, false],
            ),
            (
                source::authored_fixed(0, false, 2, 8),
                ByQueryShape,
                [true, false, false],
            ),
            (
                source::authored_fixed(0, false, 1, source::SINGLETON_FLASH_CAPACITY),
                SingletonFlash,
                [true, true, false],
            ),
            (
                source::authored_transition(0, false),
                TransitionFlash,
                [false, false, true],
            ),
        ] {
            let g = reload(g, profile);
            let n = g.nodes().values().next().unwrap();
            assert!(n.attributes.is_empty() && !n.has_runtime_artifact());
            assert_eq!(
                [ByQueryShape, SingletonFlash, TransitionFlash].map(|p| claims(&g, n, p)),
                expected
            );
            assert!(!claims(&g, &n.clone(), profile));
            let rejected = |graph: &Graph| assert!(!claims(graph, graph.node(n.id()), profile));
            let mut bad = g.clone();
            bad.set_opset_import(crate::CUDA_DOMAIN, 2);
            rejected(&bad);
            let mut bad = g.clone();
            bad.node_mut(n.id())
                .attributes_mut()
                .insert("profile".into(), Attribute::Int(0));
            rejected(&bad);
            for id in n.input_values().chain(n.output_values()) {
                let mut bad = g.clone();
                let rank = g.value(id).shape().len();
                bad.value_mut(id)
                    .set_layout(nxrt_ir::TensorLayout::strided(vec![0; rank.max(1)]));
                rejected(&bad);
                let mut bad = g.clone();
                bad.value_mut(id).set_dtype(DataType::Int32);
                rejected(&bad);
            }
            let mut bad = g.clone();
            bad.replace_input(n.id(), 1, n.inputs()[0]);
            rejected(&bad);
            let mut bad = g.clone();
            bad.value_mut(n.inputs()[0].unwrap()).layout_mut().strides = Some(vec![1, 1, 1, 1]);
            rejected(&bad);
            let mut bad = g.clone();
            bad.add_input(n.inputs()[ZERO].unwrap());
            rejected(&bad);
            let mut bad = g.clone();
            let uv = n.inputs()[3].unwrap();
            bad.value_mut(uv)
                .set_shape(nxrt_ir::static_shape([1, 2, 3, 2]));
            rejected(&bad);
        }
    }

    #[test]
    fn fixed_pair_only_nominates_closed_widened_store_and_canonical_mask() {
        let fuse = Fuse(Profile::ByQueryShape);
        let g = source::authored(0, false);
        let proposals = fuse.closed_replacements(&g).unwrap();
        let [proposal] = proposals.as_slice() else {
            panic!("expected one closed candidate");
        };
        assert_eq!(proposal.source_nodes.len(), 9);
        assert_eq!(
            proposal
                .replacement
                .input_values()
                .take(6)
                .collect::<Vec<_>>(),
            g.inputs()
        );
        assert_eq!(
            proposal.replacement.output_values().collect::<Vec<_>>(),
            g.outputs()
        );
        let escapes = source::authored(0, true);
        assert!(fuse.closed_replacements(&escapes).unwrap().is_empty());
        let range = g
            .nodes()
            .values()
            .find(|node| node.op_type == "Range")
            .unwrap();
        let limit = range.inputs()[1].unwrap();
        let mut wrong_range = g.clone();
        wrong_range.set_initializer(
            limit,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![],
                5i64.to_le_bytes().to_vec(),
            ))),
        );
        assert!(fuse.closed_replacements(&wrong_range).unwrap().is_empty());

        let prefill =
            source::authored_fixed(0, false, source::PREFILL_ROWS, source::PREFILL_CACHE[2]);
        assert_eq!(fuse.closed_replacements(&prefill).unwrap().len(), 1);
        let opt_in_tiled = source::authored_fixed(0, false, 32, 64);
        assert!(fuse.closed_replacements(&opt_in_tiled).unwrap().is_empty());

        let singleton =
            source::authored_fixed(0, false, source::ROW[2], source::SINGLETON_FLASH_CAPACITY);
        assert_eq!(
            Fuse(Profile::SingletonFlash)
                .closed_replacements(&singleton)
                .unwrap()
                .len(),
            1
        );

        let transition = Fuse(Profile::TransitionFlash);
        let mut graph = source::authored_transition(0, false);
        assert_eq!(transition.closed_replacements(&graph).unwrap().len(), 1);
        let q = graph.inputs()[4];
        let mut shape = graph.value(q).shape().to_vec();
        shape[2] = Dim::Symbolic(graph.intern_symbol("unrelated_width"));
        graph.value_mut(q).set_shape(shape);
        assert!(transition.closed_replacements(&graph).unwrap().is_empty());
    }
}
