use crate::closed::DOMAIN;
#[cfg(target_os = "linux")]
use crate::hip::{GraphApi, HipKernel, InvocationGraph, overlaps, ptr_arg};
use nxrt_ep_api::{EpError, Result, TensorMetadata};
#[cfg(target_os = "linux")]
use nxrt_ep_api::{
    Kernel, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel},
};
#[cfg(target_os = "linux")]
use nxrt_ir::DeviceId;
use nxrt_ir::graph_rewrite::{self, ClosedReplacement, OptimizationPass, PassContext};
use nxrt_ir::pattern::{Match, Pattern};
use nxrt_ir::{Attribute, DataType, Dim, Graph, Node, Value, WeightRef};
use std::sync::LazyLock;
#[cfg(target_os = "linux")]
use std::{ffi::c_void, sync::Arc};

const OP: &str = "RotaryPhase";
const VERSION: u64 = 1;
const THREADS: u32 = 128;
const FLOAT: DataType = DataType::Float32;
const POSITIONS: DataType = DataType::Int64;
#[cfg(target_os = "linux")]
pub(crate) const SOURCE: &str = concat!(include_str!("rotary_phase.hip"), "\0");

static PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    Pattern::parse_ort(
        r"
        (positions, axes, frequency) => {
            cast = Cast(positions)
            column = Unsqueeze(cast, axes)
            phase = Mul(column, frequency) | Mul(frequency, column)
            cosine = Cos(phase)
            sine = Sin(phase)
            return cosine, sine
        }",
    )
    .expect("AMD rotary-phase pattern must compile")
});

pub(crate) struct Fuse;

nxrt_ir::define_operator!(pub(crate) PhaseCall, DOMAIN, OP,1,
    inputs [positions,frequency],optional [],outputs [cosine,sine],optional [],attributes []);

struct DensePhase;
impl nxrt_ep_api::registry::KernelSpec for DensePhase {
    type Op<'g> = PhaseCall;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &PhaseCall, graph: &Graph) -> bool {
        let Some(expected) = phase_shape(graph.value(op.positions), graph.value(op.frequency))
        else {
            return false;
        };
        op.cosine != op.sine
            && [op.cosine, op.sine].into_iter().all(|id| {
                let value = graph.value(id);
                value.dtype() == FLOAT
                    && value.tensor_shape().map(Vec::as_slice) == Some(&expected)
                    && dense(value)
            })
    }
}

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "amdgpu-fuse-rotary-phase"
    }

    fn run(&self, _: &mut Graph, _: &PassContext) -> graph_rewrite::Result<()> {
        // The strict Device adapter proves and binds this region. A direct
        // session has no corresponding source-region admission contract.
        Ok(())
    }

    fn closed_replacements(&self, graph: &Graph) -> graph_rewrite::Result<Vec<ClosedReplacement>> {
        crate::closed::select(graph, &PATTERN, |matched| prove(graph, matched))
    }
}

fn prove(graph: &Graph, matched: &Match<'_>) -> graph_rewrite::Result<Option<Node>> {
    for &id in matched.nodes() {
        let node = graph.node(id);
        let attrs = &node.attributes;
        if !node.overload.is_empty()
            || node.has_runtime_artifact()
            || graph.effective_opset(node) != Some(crate::ONNX_OPSET)
            || match node.op_type.as_str() {
                "Cast" => {
                    attrs.get("to").and_then(Attribute::as_int) != Some(i64::from(FLOAT.to_onnx()))
                        || attrs.iter().any(|(name, attr)| {
                            name != "to" && !(name == "saturate" && attr.as_int() == Some(1))
                        })
                }
                _ => !attrs.is_empty(),
            }
        {
            return Ok(None);
        }
    }
    let capture = |name| {
        matched.value(name).map(|value| {
            value
                .expect("fixed AMD rotary pattern binds each value")
                .id()
        })
    };
    let positions = capture("positions")?;
    let axes = capture("axes")?;
    let frequency = capture("frequency")?;
    let cosine = capture("cosine")?;
    let sine = capture("sine")?;
    if [cosine, sine]
        .into_iter()
        .any(|id| !graph.value(id).is_graph_output() && graph.uses(id).is_empty())
    {
        return Ok(None);
    }
    let Some(WeightRef::Inline(axes_data)) = graph
        .initializer(axes)
        .filter(|_| graph.is_constant_initializer(axes))
    else {
        return Ok(None);
    };
    let Ok(bytes) = <[u8; 8]>::try_from(axes_data.data.as_ref()) else {
        return Ok(None);
    };
    if axes_data.dtype != POSITIONS
        || axes_data.dims != [1]
        || graph.value(axes).dtype() != POSITIONS
        || graph.value(axes).tensor_shape().map(Vec::as_slice) != Some(&[Dim::Static(1)])
        || nxrt_ir::try_resolve_axis(i64::from_le_bytes(bytes), 3) != Some(2)
    {
        return Ok(None);
    }
    let Some(shape) = phase_shape(graph.value(positions), graph.value(frequency)) else {
        return Ok(None);
    };
    let mut column = shape;
    column[2] = Dim::Static(1);
    for (name, expected) in [
        ("cast", &shape[..2]),
        ("column", &column[..]),
        ("phase", &shape[..]),
        ("cosine", &shape[..]),
        ("sine", &shape[..]),
    ] {
        let value = graph.value(capture(name)?);
        if value.dtype() != FLOAT
            || value.tensor_shape().map(Vec::as_slice) != Some(expected)
            || !dense(value)
        {
            return Ok(None);
        }
    }
    let mut node = PhaseCall {
        positions,
        frequency,
        cosine,
        sine,
    }
    .into_node();
    node.set_id(
        graph
            .value(cosine)
            .producer()
            .expect("defined pattern output"),
    );
    Ok(Some(node))
}

fn dense(value: &Value) -> bool {
    nxrt_ir::LayoutConstraint::Contiguous.accepts_value(value)
}

fn phase_shape(positions: &Value, frequency: &Value) -> Option<[Dim; 3]> {
    let [batch, seq] = positions.tensor_shape()?.as_slice() else {
        return None;
    };
    let [Dim::Static(width)] = frequency.tensor_shape()?.as_slice() else {
        return None;
    };
    (positions.dtype() == POSITIONS
        && frequency.dtype() == FLOAT
        && *width > 0
        && dense(positions)
        && dense(frequency))
    .then_some([*batch, *seq, Dim::Static(*width)])
}

pub(crate) fn matches(node: &Node) -> bool {
    node.domain() == DOMAIN && node.op_type == OP
}

pub(crate) fn check_node(graph: &Graph, node: &Node, opset: u64) -> Result<()> {
    if !matches(node)
        || opset != VERSION
        || graph.opset_import(DOMAIN) != Some(VERSION)
        || !graph
            .try_node(node.id())
            .is_some_and(|live| std::ptr::eq(live, node))
        || nxrt_ep_api::registry::select_typed_node(&[DensePhase], graph, node, graph).is_none()
    {
        return Err(unavailable(
            "bind a live revision 1 RotaryPhase with dense INT64 positions, a nonempty FP32 frequency vector and ordered FP32 cosine and sine tensors",
        ));
    }
    Ok(())
}

fn unavailable(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU rotary phase: {reason}"))
}

#[cfg(target_os = "linux")]
pub(crate) fn replay_width(graph: &Graph, node: &Node, opset: u64) -> Result<usize> {
    check_node(graph, node, opset)?;
    let ([Some(positions), Some(frequency)], [Some(cosine), Some(sine)]) =
        (node.inputs(), node.outputs())
    else {
        return Err(unavailable(
            "bind the ordered retained rotary operands and results",
        ));
    };
    if !graph.inputs().contains(positions)
        || graph.is_initializer(*positions)
        || graph.value(*positions).producer().is_some()
        || graph.inputs().contains(frequency)
        || graph.initializer(*frequency).is_none()
        || graph.value(*frequency).producer().is_some()
    {
        return Err(unavailable(
            "retained rotary phase needs live Host positions and an immutable Compile-owned frequency vector",
        ));
    }
    for (result, slot) in [(cosine, 1), (sine, 2)] {
        let uses = graph.uses(*result);
        if graph.outputs().contains(result)
            || uses.is_empty()
            || uses.iter().any(|&(user, operand)| {
                let user = graph.node(user);
                operand != slot
                    || !crate::rotary_embedding::matches(user)
                    || !matches!(user.inputs(), [Some(_), c, s]
                        if *c == Some(*cosine) && *s == Some(*sine))
            })
        {
            return Err(unavailable(
                "retain cosine and sine only as ordered private scratch for their exact RotaryEmbedding consumers",
            ));
        }
    }
    graph.value(*frequency).shape()[0]
        .as_static()
        .ok_or_else(|| unavailable("bind a statically certified rotary frequency width"))
}

fn geometry(inputs: &[TensorMetadata<'_>]) -> Result<([usize; 3], usize, u32)> {
    let [positions, frequency] = inputs else {
        return Err(unavailable("bind positions and frequency"));
    };
    let (&[batch, seq], &[width]) = (positions.shape, frequency.shape) else {
        return Err(unavailable(format!(
            "expected rank-2 positions and rank-1 frequency, got {:?} and {:?}",
            positions.shape, frequency.shape
        )));
    };
    if !positions.present
        || !frequency.present
        || positions.dtype != POSITIONS
        || frequency.dtype != FLOAT
        || width == 0
    {
        return Err(unavailable(format!(
            "bind present INT64 positions and nonempty FP32 frequency, got {positions:?} and {frequency:?}"
        )));
    }
    let output = [batch, seq, width];
    let limit = isize::MAX as usize;
    let count = nxrt_ir::checked_numel(&output)
        .filter(|&n| n <= limit / size_of::<f32>())
        .filter(|_| width <= limit / size_of::<f32>())
        .filter(|&n| n / width <= limit / size_of::<i64>())
        .and_then(|n| Some((n, u32::try_from(n.div_ceil(THREADS as usize)).ok()?)))
        .filter(|&(_, blocks)| blocks.checked_mul(THREADS).is_some())
        .ok_or_else(|| unavailable(format!(
            "shape {output:?} exceeds HIP grid or addressable storage limits; split batch or sequence"
        )))?;
    Ok((output, count.0, count.1))
}

#[cfg(target_os = "linux")]
pub(crate) struct RotaryPhase {
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
    pub(crate) retained: Option<(GraphApi, usize)>,
}

#[cfg(target_os = "linux")]
impl RotaryPhase {
    pub(crate) fn replay_width(&self) -> Option<usize> {
        self.retained
            .filter(|_| self.kernel.replay_supported())
            .map(|(_, width)| width)
    }

    fn check_replay_geometry(&self, shape: [usize; 3], count: usize) -> Result<()> {
        if let Some((_, width)) = self.retained
            && (shape[2] != width || count == 0)
        {
            return Err(unavailable(format!(
                "bind nonempty retained phase with compiled width {width}, got {shape:?}"
            )));
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Kernel for RotaryPhase {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let (output, count, _) = geometry(inputs)?;
        self.check_replay_geometry(output, count)?;
        Ok(Some(vec![output.to_vec(), output.to_vec()]))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        self.retained.map(|_| self as &dyn DeviceRecordingKernel)
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        if self.retained.is_some() {
            return Err(unavailable(
                "direct execution is disabled for retained rotary phase",
            ));
        }
        self.execute_bound(inputs, outputs, None)
    }
}

#[cfg(target_os = "linux")]
impl DeviceRecordingKernel for RotaryPhase {
    fn begin_recording(&self, stream: std::num::NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        let (api, _) = self
            .retained
            .ok_or_else(|| unavailable("ordinary rotary phase cannot record"))?;
        InvocationGraph::for_partition(&self.kernel, api, stream)
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        let recording = InvocationGraph::from_recording(recording)?;
        if self.retained.is_none() || !recording.is_retained() {
            return Err(unavailable(
                "use the certified Native retained rotary phase route",
            ));
        }
        self.execute_bound(inputs, outputs, Some(recording))
    }
}

#[cfg(target_os = "linux")]
impl RotaryPhase {
    fn execute_bound(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        recording: Option<&mut InvocationGraph>,
    ) -> Result<()> {
        let ([positions, frequency], [cosine, sine]) = (inputs, outputs) else {
            return Err(unavailable("bind positions, frequency, cosine and sine"));
        };
        let (shape, count, blocks) = geometry(&[
            TensorMetadata::new(positions.dtype, positions.shape, !positions.is_absent()),
            TensorMetadata::new(frequency.dtype, frequency.shape, !frequency.is_absent()),
        ])?;
        self.check_replay_geometry(shape, count)?;
        for input in inputs {
            input.validate()?;
            if input.device != self.device || !input.is_contiguous() {
                return Err(unavailable(format!(
                    "bind dense positions and frequency on {:?}",
                    self.device
                )));
            }
        }
        for output in [&*cosine, &*sine] {
            output.validate()?;
            if output.device != self.device
                || !output.is_contiguous()
                || output.is_absent()
                || output.dtype != FLOAT
                || output.shape != shape
            {
                return Err(unavailable(format!(
                    "bind both outputs as dense FP32 {shape:?} on {:?}; got {:?} on {:?}",
                    self.device, output.shape, output.device
                )));
            }
        }
        if count == 0 {
            return Ok(());
        }

        let mut pos = positions.data_ptr::<c_void>();
        let mut freq = frequency.data_ptr::<c_void>();
        let mut cos = cosine.data_ptr_mut::<c_void>();
        let mut sin = sine.data_ptr_mut::<c_void>();
        let bytes = count * size_of::<f32>();
        if !pos.addr().is_multiple_of(align_of::<i64>())
            || [freq.addr(), cos.addr(), sin.addr()]
                .into_iter()
                .any(|addr| !addr.is_multiple_of(align_of::<f32>()))
        {
            return Err(unavailable(
                "bind naturally aligned device operands and results",
            ));
        }
        if overlaps(cos.addr(), bytes, sin.addr(), bytes)
            || [cos.addr(), sin.addr()].into_iter().any(|out| {
                overlaps(out, bytes, pos.addr(), positions.byte_size())
                    || overlaps(out, bytes, freq.addr(), frequency.byte_size())
            })
        {
            return Err(unavailable(
                "bind disjoint writable cosine and sine storage outside both inputs",
            ));
        }
        let mut count = count as u64;
        let mut width = shape[2] as u64;
        let mut args = [
            ptr_arg(&mut pos),
            ptr_arg(&mut freq),
            ptr_arg(&mut cos),
            ptr_arg(&mut sin),
            ptr_arg(&mut count),
            ptr_arg(&mut width),
        ];
        if let Some(recording) = recording {
            // SAFETY: The original phase ABI is unchanged. The retained
            // host owns both checked outputs and inputs through its fence.
            return unsafe {
                self.kernel.record_graph_node(
                    recording,
                    "retained rotary phase",
                    blocks,
                    THREADS,
                    &mut args,
                )
            };
        }
        // SAFETY: ABI, device, extent, alignment and disjointness were checked;
        // launch synchronizes before the device borrows end.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }
    }
}

#[cfg(test)]
#[path = "rotary_phase_tests.rs"]
mod tests;
