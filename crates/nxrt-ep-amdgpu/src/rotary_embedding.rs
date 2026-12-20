use std::{ffi::c_void, sync::Arc};

use nxrt_ep_api::{
    EpError, Kernel, Result, TensorMetadata, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel},
};
use nxrt_ir::{Attribute, DataType, DeviceId, Dim, Graph, Node, Shape, TensorLayout};

use crate::hip::{GraphApi, HipKernel, InvocationGraph, overlaps, ptr_arg};

const THREADS: u32 = 128;
const FLOAT: DataType = DataType::Float32;
pub(crate) const SOURCE: &str = concat!(include_str!("rotary_embedding.hip"), "\0");

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "RotaryEmbedding"
}

fn unavailable(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU RotaryEmbedding: {reason}"))
}

pub(crate) struct Spec {
    heads: usize,
    width: usize,
    interleaved: bool,
}

impl Spec {
    pub(crate) fn parse(node: &Node, opset: u64) -> Result<Self> {
        if !matches(node)
            || opset != crate::ONNX_OPSET
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || !matches!(
                node.inputs(),
                [Some(_), Some(_), Some(_)] | [Some(_), Some(_), Some(_), None]
            )
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(unavailable(
                "use the standard opset-29 operator with X and preindexed cosine/sine; the position_ids variant is not supported",
            ));
        }
        let mut spec = Self {
            heads: 0,
            width: 0,
            interleaved: false,
        };
        for (name, value) in &node.attributes {
            match (name.as_str(), value) {
                ("num_heads", Attribute::Int(n)) if *n > 0 => {
                    spec.heads = usize::try_from(*n)
                        .map_err(|_| unavailable(format!("num_heads={n} does not fit usize")))?;
                }
                ("rotary_embedding_dim", Attribute::Int(n)) if *n >= 0 => {
                    spec.width = usize::try_from(*n).map_err(|_| {
                        unavailable(format!("rotary_embedding_dim={n} does not fit usize"))
                    })?;
                }
                ("interleaved", Attribute::Int(n @ (0 | 1))) => spec.interleaved = *n == 1,
                _ => {
                    return Err(unavailable(format!(
                        "unsupported {name}={value:?}; use positive num_heads, nonnegative rotary_embedding_dim and boolean interleaved"
                    )));
                }
            }
        }
        if spec.heads == 0 {
            return Err(unavailable("declare num_heads for rank-3 X"));
        }
        Ok(spec)
    }

    fn widths(&self, hidden: usize) -> Result<(usize, usize)> {
        if hidden == 0 || !hidden.is_multiple_of(self.heads) {
            return Err(unavailable(format!(
                "hidden width {hidden} must be a positive multiple of num_heads={}",
                self.heads
            )));
        }
        let head = hidden / self.heads;
        let rotary = if self.width == 0 { head } else { self.width };
        if rotary > head || !rotary.is_multiple_of(2) {
            return Err(unavailable(format!(
                "rotary width {rotary} must be even and at most the head width {head}"
            )));
        }
        Ok((head, rotary))
    }

    pub(crate) fn check_inputs(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        let arity = shapes.len();
        let [x, cos, sin, ..] = shapes else {
            return Err(unavailable("bind three input shapes"));
        };
        if arity > 4 || dtypes.len() != arity || layouts.len() != arity {
            return Err(unavailable(
                "bind shape, dtype and layout metadata for X, cosine and sine",
            ));
        };
        // `parse` has already proved that any fourth slot is absent.
        let [b, s, Dim::Static(hidden)] = x.as_slice() else {
            return Err(unavailable("bind rank-3 X with known hidden width"));
        };
        let (_, rotary) = self.widths(*hidden)?;
        let expected = [*b, *s, Dim::Static(rotary / 2)];
        if dtypes[..3] != [FLOAT; 3] || cos.as_slice() != expected || sin.as_slice() != expected {
            return Err(unavailable(format!(
                "bind FP32 X and matching cosine/sine {expected:?}; got {dtypes:?} with cosine {cos:?} and sine {sin:?}"
            )));
        }
        if layouts[..3].iter().zip(shapes).any(|(layout, shape)| {
            layout.strides.is_some()
                && !nxrt_ir::as_static_shape(shape).is_some_and(|s| layout.is_contiguous(&s))
        }) {
            return Err(unavailable("materialize noncontiguous X, cosine or sine"));
        }
        Ok(())
    }

    fn geometry(&self, x: &[usize], cos: &[usize], sin: &[usize]) -> Result<(usize, usize, usize)> {
        let &[b, s, hidden] = x else {
            return Err(unavailable(format!("bind rank-3 X, got {x:?}")));
        };
        let (head, rotary) = self.widths(hidden)?;
        let expected = [b, s, rotary / 2];
        if cos != expected || sin != expected {
            return Err(unavailable(format!(
                "bind cosine and sine {expected:?}; got {cos:?} and {sin:?}"
            )));
        }
        Ok((hidden, head, rotary))
    }
}

pub(crate) fn replay_spec(graph: &Graph, node: &Node, opset: u64) -> Result<(Spec, [usize; 3])> {
    let spec = Spec::parse(node, opset)?;
    let ([Some(x), Some(cosine), Some(sine)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return Err(unavailable(
            "bind only the certified activation, cosine and sine, and one result",
        ));
    };
    if [x, cosine, sine].iter().any(|id| {
        graph.inputs().contains(id)
            || graph.outputs().contains(id)
            || graph.value(**id).producer().is_none()
    }) || graph.outputs().contains(y)
    {
        return Err(unavailable(
            "retained RotaryEmbedding operands and result must be internal scratch",
        ));
    }
    let phase = graph
        .value(*cosine)
        .producer()
        .map(|id| graph.node(id))
        .filter(|node| {
            crate::rotary_phase::matches(node) && node.outputs() == [Some(*cosine), Some(*sine)]
        })
        .ok_or_else(|| unavailable("bind cosine then sine from the same compiled rotary phase"))?;
    let phase_width =
        crate::rotary_phase::replay_width(graph, phase, graph.effective_opset(phase).unwrap_or(0))?;
    let [x, cosine, sine, y] = [x, cosine, sine, y].map(|id| graph.value(*id));
    let operands = [x, cosine, sine];
    spec.check_inputs(
        &operands.map(|v| v.shape().to_vec()),
        &operands.map(|v| v.dtype()),
        &operands.map(|v| v.layout.clone()),
    )?;
    let Some(hidden) = x.shape().last().and_then(|dim| dim.as_static()) else {
        return Err(unavailable("bind the compile-known activation width"));
    };
    if y.dtype() != FLOAT
        || y.tensor_shape() != x.tensor_shape()
        || !(y.layout.strides.is_none()
            || nxrt_ir::as_static_shape(y.shape()).is_some_and(|s| y.layout.is_contiguous(&s)))
    {
        return Err(unavailable(
            "retained RotaryEmbedding Y must preserve the dense FP32 activation shape",
        ));
    }
    Ok((spec, [hidden, phase_width, phase_width]))
}

pub(crate) struct RotaryEmbedding {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
    pub(crate) retained: Option<(GraphApi, [usize; 3])>,
}

impl RotaryEmbedding {
    pub(crate) fn replay_widths(&self) -> Option<[usize; 3]> {
        self.retained
            .filter(|_| self.kernel.replay_supported())
            .map(|(_, widths)| widths)
    }

    fn check_replay_geometry(&self, x: &[usize], hidden: usize, rotary: usize) -> Result<()> {
        if let Some((_, widths)) = self.retained
            && (widths != [hidden, rotary / 2, rotary / 2] || x.contains(&0))
        {
            return Err(unavailable(format!(
                "bind nonempty retained X and phase with compiled widths {widths:?}; got {x:?} and phase width {}",
                rotary / 2
            )));
        }
        Ok(())
    }
}

impl Kernel for RotaryEmbedding {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.retained.is_some()
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if self.retained.is_none() {
            return Ok(None);
        }
        let [x, cosine, sine] = inputs else {
            return Err(unavailable(
                "bind X and both phase inputs for retained metadata",
            ));
        };
        if inputs
            .iter()
            .any(|input| !input.present || input.dtype != FLOAT)
        {
            return Err(unavailable(
                "bind all three retained operands as present FP32 tensors",
            ));
        }
        let (hidden, _, rotary) = self.spec.geometry(x.shape, cosine.shape, sine.shape)?;
        self.check_replay_geometry(x.shape, hidden, rotary)?;
        Ok(Some(vec![x.shape.to_vec()]))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        self.retained.map(|_| self as &dyn DeviceRecordingKernel)
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        if self.retained.is_some() {
            return Err(unavailable(
                "direct execution is disabled for retained RotaryEmbedding",
            ));
        }
        self.execute_bound(inputs, outputs, None)
    }
}

impl DeviceRecordingKernel for RotaryEmbedding {
    fn begin_recording(&self, stream: std::num::NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        let (api, _) = self
            .retained
            .ok_or_else(|| unavailable("ordinary RotaryEmbedding cannot record"))?;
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
                "use the certified Native retained RotaryEmbedding route",
            ));
        }
        self.execute_bound(inputs, outputs, Some(recording))
    }
}

impl RotaryEmbedding {
    fn execute_bound(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        recording: Option<&mut InvocationGraph>,
    ) -> Result<()> {
        let [y] = outputs else {
            return Err(unavailable("bind one result Y"));
        };
        let (x, cos, sin) = match inputs {
            [x, cos, sin] => (x, cos, sin),
            [x, cos, sin, positions] if positions.is_absent() => (x, cos, sin),
            _ => {
                return Err(unavailable(
                    "bind X and preindexed cosine/sine without position_ids",
                ));
            }
        };
        let (hidden, head, rotary) = self.spec.geometry(x.shape, cos.shape, sin.shape)?;
        self.check_replay_geometry(x.shape, hidden, rotary)?;
        if y.shape != x.shape {
            return Err(unavailable(format!(
                "bind Y with the activation shape {:?}, got {:?}",
                x.shape, y.shape
            )));
        }

        for input in [x, cos, sin] {
            input.validate()?;
            if input.dtype != FLOAT || input.device != self.device || !input.is_contiguous() {
                return Err(unavailable(format!(
                    "bind dense FP32 operands on {:?}",
                    self.device
                )));
            }
        }
        let count = y.validate()?;
        if y.dtype != FLOAT || y.device != self.device || !y.is_contiguous() {
            return Err(unavailable(format!(
                "bind dense FP32 Y on {:?}",
                self.device
            )));
        }
        let blocks = u32::try_from(count.div_ceil(THREADS as usize))
            .ok()
            .filter(|&n| n.checked_mul(THREADS).is_some())
            .ok_or_else(|| {
                unavailable("output exceeds HIP grid limits; split batch or sequence")
            })?;
        if count == 0 {
            return Ok(());
        }
        let mut source = x.data_ptr::<c_void>();
        let mut cosine = cos.data_ptr::<c_void>();
        let mut sine = sin.data_ptr::<c_void>();
        let mut output = y.data_ptr_mut::<c_void>();
        if [source.addr(), cosine.addr(), sine.addr(), output.addr()]
            .into_iter()
            .any(|addr| !addr.is_multiple_of(align_of::<f32>()))
            || [
                (source, x.byte_size()),
                (cosine, cos.byte_size()),
                (sine, sin.byte_size()),
            ]
            .into_iter()
            .any(|(ptr, size)| overlaps(ptr.addr(), size, output.addr(), y.byte_size()))
        {
            return Err(unavailable(
                "bind aligned device tensors and disjoint writable Y",
            ));
        }
        let mut count = count as u64;
        let mut hidden = hidden as u64;
        let mut head = head as u64;
        let mut rotary = rotary as u64;
        let mut interleaved = u32::from(self.spec.interleaved);
        let mut args = [
            ptr_arg(&mut source),
            ptr_arg(&mut cosine),
            ptr_arg(&mut sine),
            ptr_arg(&mut output),
            ptr_arg(&mut count),
            ptr_arg(&mut hidden),
            ptr_arg(&mut head),
            ptr_arg(&mut rotary),
            ptr_arg(&mut interleaved),
        ];
        if let Some(recording) = recording {
            // SAFETY: The original RotaryEmbedding ABI is unchanged. The
            // retained host pins activation, both phases and Y through its fence.
            return unsafe {
                self.kernel.record_graph_node(
                    recording,
                    "retained RotaryEmbedding",
                    blocks,
                    THREADS,
                    &mut args,
                )
            };
        }
        // SAFETY: ABI, device, shapes, extents and disjoint output storage are
        // checked above, and launch completes before the borrows end.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, SymbolId, ValueId};

    #[test]
    fn validates_head_width_and_preindexed_symbolic_phase_shape() {
        let mut node = Node::new(
            NodeId(0),
            "RotaryEmbedding",
            vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
            vec![ValueId(3)],
        );
        node.attributes
            .insert("num_heads".into(), Attribute::Int(3));
        node.attributes
            .insert("rotary_embedding_dim".into(), Attribute::Int(4));
        let spec = Spec::parse(&node, 29).unwrap();
        let b = Dim::Symbolic(SymbolId(0));
        let s = Dim::Symbolic(SymbolId(1));
        let phase = vec![b, s, 2.into()];
        let check = |hidden, sin: Shape| {
            spec.check_inputs(
                &[vec![b, s, Dim::Static(hidden)], phase.clone(), sin],
                &[FLOAT; 3],
                &std::array::from_fn::<_, 3, _>(|_| TensorLayout::contiguous()),
            )
        };
        assert!(check(18, phase.clone()).is_ok());
        assert!(
            check(17, phase.clone())
                .unwrap_err()
                .to_string()
                .contains("num_heads")
        );
        assert!(
            check(9, phase.clone())
                .unwrap_err()
                .to_string()
                .contains("head width")
        );
        assert!(
            check(18, vec![b, Dim::Symbolic(SymbolId(2)), 2.into()])
                .unwrap_err()
                .to_string()
                .contains("matching cosine/sine")
        );
        let mut slots = vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2)), None];
        node.set_inputs(slots.clone());
        assert!(Spec::parse(&node, 29).is_ok());
        slots[3] = Some(ValueId(4));
        node.set_inputs(slots);
        assert!(
            Spec::parse(&node, 29)
                .err()
                .unwrap()
                .to_string()
                .contains("position_ids")
        );
    }
}
