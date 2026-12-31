#[cfg(target_os = "linux")]
use crate::hip::{GraphApi, HipKernel, InvocationGraph, overlaps, ptr_arg};
use nxrt_ep_api::{EpError, Result};
#[cfg(target_os = "linux")]
use nxrt_ep_api::{
    Kernel, TensorMetadata, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel},
};
#[cfg(target_os = "linux")]
use nxrt_ir::DeviceId;
use nxrt_ir::{Attribute, DataType, Graph, Node, Shape, TensorLayout};
#[cfg(target_os = "linux")]
use std::{ffi::c_void, sync::Arc};
pub(crate) const THREADS: u32 = 128;
#[cfg(target_os = "linux")]
const SHARED_BYTES: u32 = THREADS * size_of::<f32>() as u32;
#[cfg(target_os = "linux")]
pub(crate) const SOURCE: &str = concat!(include_str!("rms_norm.hip"), "\0");

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "RMSNormalization"
}

fn unavailable(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU opset-29 RMSNormalization: {reason}"))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Spec {
    axis: i64,
    pub(crate) epsilon: f32,
}

impl Spec {
    // The fused operator always normalizes the final axis in FP32.
    pub(crate) fn final_axis(epsilon: f32) -> Self {
        Self { axis: -1, epsilon }
    }
    pub(crate) fn parse(node: &Node, opset: u64) -> Result<Self> {
        if !matches(node)
            || opset != crate::ONNX_OPSET
            || !node.overload.is_empty()
            || !matches!(node.inputs(), [Some(_), Some(_)])
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(unavailable(
                "requires the standard opset-29 operator with X, scale and one output",
            ));
        }
        let mut spec = Self {
            axis: -1,
            epsilon: 1e-5,
        };
        for (name, value) in &node.attributes {
            match (name.as_str(), value) {
                ("axis", Attribute::Int(axis)) => spec.axis = *axis,
                ("epsilon", Attribute::Float(epsilon))
                    if epsilon.is_finite() && *epsilon >= 0.0 =>
                {
                    spec.epsilon = *epsilon;
                }
                ("stash_type", Attribute::Int(1)) => {}
                _ => {
                    return Err(unavailable(format!(
                        "unsupported {name}={value:?}; use finite nonnegative epsilon and FLOAT stash_type=1",
                    )));
                }
            }
        }
        Ok(spec)
    }

    fn check_width(&self, rank: usize, x: Option<usize>, scale: Option<usize>) -> Result<usize> {
        if nxrt_ir::try_resolve_axis(self.axis, rank) != rank.checked_sub(1) || rank == 0 {
            return Err(unavailable(format!(
                "axis {} must be the final axis of rank-{rank} X; use another provider to normalize multiple axes",
                self.axis
            )));
        }
        if let Some(width) = x
            && width > 0
            && scale == Some(width)
        {
            return Ok(width);
        }
        Err(unavailable(format!(
            "X final extent {x:?} and scale extent {scale:?} must have the same known positive width; bind a matching vector scale"
        )))
    }

    pub(crate) fn check_inputs(
        &self,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> Result<()> {
        let ([x, scale], [x_layout, scale_layout]) = (shapes, layouts) else {
            return Err(unavailable(
                "bind shape and layout metadata for X and scale",
            ));
        };
        if dtypes != [DataType::Float32; 2] || scale.len() != 1 {
            return Err(unavailable(format!(
                "requires FP32 X and a rank-1 FP32 scale, got {dtypes:?} and scale shape {scale:?}"
            )));
        }
        let width = self.check_width(
            x.len(),
            x.last().and_then(|dim| dim.as_static()),
            scale[0].as_static(),
        )?;
        let concrete_x = nxrt_ir::as_static_shape(x);
        if !(x_layout.strides.is_none()
            || concrete_x
                .as_ref()
                .is_some_and(|shape| x_layout.is_contiguous(shape)))
            || !scale_layout.is_contiguous(&[width])
        {
            return Err(unavailable(
                "materialize noncontiguous X or scale before binding",
            ));
        }
        if let Some(x) = concrete_x {
            self.geometry(&x, &[width])?;
        }
        Ok(())
    }

    pub(crate) fn geometry(&self, x: &[usize], scale: &[usize]) -> Result<(usize, u32)> {
        let [scale] = scale else {
            return Err(unavailable("scale must be a rank-1 vector"));
        };
        let width = self.check_width(x.len(), x.last().copied(), Some(*scale))?;
        let blocks = nxrt_ir::checked_numel(&x[..x.len() - 1])
            .filter(|&rows| {
                width <= isize::MAX as usize / size_of::<f32>()
                    && rows <= isize::MAX as usize / size_of::<f32>() / width
            })
            .and_then(|rows| u32::try_from(rows).ok())
            .filter(|&blocks| blocks.checked_mul(THREADS).is_some())
            .ok_or_else(|| {
                unavailable(format!(
                    "X shape {x:?} exceeds HIP grid or addressable storage limits; split the batch or sequence"
                ))
            })?;
        Ok((width, blocks))
    }
}

#[cfg(target_os = "linux")]
pub(crate) struct RmsNorm {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
    pub(crate) graph_api: Option<GraphApi>,
}

pub(crate) fn replay_spec(graph: &Graph, node: &Node, opset: u64) -> Result<Spec> {
    let spec = Spec::parse(node, opset)?;
    let ([Some(x), Some(scale)], [Some(y)]) = (node.inputs(), node.outputs()) else {
        return Err(unavailable("bind input, immutable scale and output"));
    };
    if node.has_runtime_artifact()
        || graph.inputs().contains(scale)
        || graph.value(*scale).producer().is_some()
        || graph.value(*x).producer().is_none()
    {
        return Err(unavailable(
            "retained RMSNorm requires an internal typed input and immutable compiled scale",
        ));
    }
    let [x, scale, y] = [x, scale, y].map(|id| graph.value(*id));
    spec.check_inputs(
        &[x.shape().to_vec(), scale.shape().to_vec()],
        &[x.dtype(), scale.dtype()],
        &[x.layout.clone(), scale.layout.clone()],
    )?;
    if y.dtype() != DataType::Float32
        || y.shape() != x.shape()
        || !(y.layout.strides.is_none()
            || nxrt_ir::as_static_shape(y.shape())
                .is_some_and(|shape| y.layout.is_contiguous(&shape)))
    {
        return Err(unavailable(
            "retained RMSNorm output must preserve the exact dense FP32 input shape",
        ));
    }
    Ok(spec)
}

#[cfg(target_os = "linux")]
impl Kernel for RmsNorm {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.graph_api.is_some()
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if self.graph_api.is_none() {
            return Ok(None);
        }
        let [x, scale] = inputs else {
            return Err(unavailable("bind FP32 input and scale metadata"));
        };
        if !x.present
            || !scale.present
            || x.dtype != DataType::Float32
            || scale.dtype != DataType::Float32
        {
            return Err(unavailable("bind present FP32 input and scale metadata"));
        }
        let (_, blocks) = self.spec.geometry(x.shape, scale.shape)?;
        if blocks == 0 {
            return Err(unavailable(
                "retained RMSNorm requires nonempty logical rows",
            ));
        }
        Ok(Some(vec![x.shape.to_vec()]))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        self.graph_api.map(|_| self as &dyn DeviceRecordingKernel)
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        if self.graph_api.is_some() {
            return Err(unavailable(
                "use the retained Native replay path; direct execution is disabled",
            ));
        }
        self.execute_bound(inputs, outputs, None)
    }
}

#[cfg(target_os = "linux")]
impl DeviceRecordingKernel for RmsNorm {
    fn begin_recording(&self, stream: std::num::NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        let api = self
            .graph_api
            .ok_or_else(|| unavailable("ordinary RMSNorm cannot begin retained recording"))?;
        InvocationGraph::for_partition(&self.kernel, api, stream)
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        let recording = InvocationGraph::from_recording(recording)?;
        if self.graph_api.is_none() || !recording.is_retained() {
            return Err(unavailable(
                "use the certified retained Native recording with a compiled input route",
            ));
        }
        self.execute_bound(inputs, outputs, Some(recording))
    }
}

#[cfg(target_os = "linux")]
impl RmsNorm {
    fn execute_bound(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        recording: Option<&mut InvocationGraph>,
    ) -> Result<()> {
        let ([x, scale], [y]) = (inputs, outputs) else {
            return Err(unavailable("bind X, scale and one output"));
        };
        let (width, blocks) = self.spec.geometry(x.shape, scale.shape)?;
        x.validate()?;
        scale.validate()?;
        y.validate()?;
        if [x, scale]
            .iter()
            .any(|v| v.dtype != DataType::Float32 || v.device != self.device || !v.is_contiguous())
            || y.dtype != DataType::Float32
            || y.device != self.device
            || !y.is_contiguous()
            || y.shape != x.shape
            || y.is_absent()
            || scale.is_absent()
            || (blocks != 0 && x.is_absent())
        {
            return Err(unavailable(format!(
                "bind dense FP32 X, scale and Y on {:?} with Y.shape == X.shape; got Y {:?} and X {:?}",
                self.device, y.shape, x.shape
            )));
        }
        if blocks == 0 {
            if recording.is_some() {
                return Err(unavailable(
                    "retained RMSNorm requires nonempty logical rows",
                ));
            }
            return Ok(());
        }
        let mut src = x.data_ptr::<c_void>();
        let mut weight = scale.data_ptr::<c_void>();
        let mut dst = y.data_ptr_mut::<c_void>();
        if recording.is_some()
            && [src.addr(), weight.addr(), dst.addr()]
                .into_iter()
                .any(|address| !address.is_multiple_of(align_of::<f32>()))
        {
            return Err(unavailable(
                "bind naturally aligned FP32 storage for retained RMSNorm",
            ));
        }
        if [(src, x.byte_size()), (weight, scale.byte_size())]
            .into_iter()
            .any(|(ptr, len)| overlaps(ptr.addr(), len, dst.addr(), y.byte_size()))
        {
            return Err(unavailable("bind Y in storage disjoint from X and scale"));
        }
        let mut width = width as u64;
        let mut epsilon = self.spec.epsilon;
        if let Some(recording) = recording {
            // SAFETY: The existing ABI, including dynamic LDS, is unchanged.
            // Native retains the checked input, scale and output through its fence.
            return unsafe {
                record_rms(
                    &self.kernel,
                    recording,
                    blocks,
                    width,
                    epsilon,
                    [src, weight],
                    dst,
                )
            };
        }
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut weight),
            ptr_arg(&mut dst),
            ptr_arg(&mut width),
            ptr_arg(&mut epsilon),
        ];
        // SAFETY: ABI, device, extent and disjointness were checked above, and
        // the buffers stay borrowed until the stream completes.
        unsafe {
            self.kernel
                .launch_with_shared(blocks, THREADS, SHARED_BYTES, &mut args)
        }
    }
}

/// # Safety
/// The caller must bind the checked dense rows and immutable scale on the graph's
/// device. X and Y must be disjoint or exactly equal; scale never aliases Y.
/// The graph must own and fence all bindings, and order the producer of X first.
#[cfg(target_os = "linux")]
pub(crate) unsafe fn record_rms(
    kernel: &Arc<HipKernel>,
    graph: &mut InvocationGraph,
    blocks: u32,
    mut width: u64,
    mut epsilon: f32,
    [mut x, mut scale]: [*const c_void; 2],
    mut y: *mut c_void,
) -> Result<()> {
    // Each block reduces an entire row before any lane writes its own columns.
    unsafe {
        kernel.record_graph_node_with_shared(
            graph,
            "retained RMSNorm",
            blocks,
            THREADS,
            SHARED_BYTES,
            &mut [
                ptr_arg(&mut x),
                ptr_arg(&mut scale),
                ptr_arg(&mut y),
                ptr_arg(&mut width),
                ptr_arg(&mut epsilon),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Dim, NodeId, SymbolId, ValueId, static_shape};

    #[test]
    fn retained_rms_shape_preservation_refuses_mismatched_output_or_scale() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let axis = Dim::Symbolic(graph.intern_symbol("seq"));
        let shape = vec![axis, 64.into()];
        let host = graph.create_value(DataType::Float32, shape.clone());
        let x = graph.create_value(DataType::Float32, shape.clone());
        let y = graph.create_value(DataType::Float32, shape);
        let scale = graph.create_value(DataType::Float32, vec![64.into()]);
        graph.set_inputs(vec![host]);
        graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(host)], vec![x]));
        let id = graph.insert_node(Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(x), Some(scale)],
            vec![y],
        ));
        replay_spec(&graph, graph.node(id), 29).unwrap();
        graph.value_mut(scale).set_dim(0, 63.into());
        assert!(replay_spec(&graph, graph.node(id), 29).is_err());
        graph.value_mut(scale).set_dim(0, 64.into());
        let another = graph.intern_symbol("not_seq");
        graph.value_mut(y).set_dim(0, Dim::Symbolic(another));
        assert!(replay_spec(&graph, graph.node(id), 29).is_err());
        graph.value_mut(y).set_dim(0, axis);
        graph.insert_input(1, scale);
        assert!(replay_spec(&graph, graph.node(id), 29).is_err());
    }

    #[test]
    fn symbolic_batch_requires_a_known_compatible_scale_and_final_axis() {
        let mut node = Node::new(
            NodeId(0),
            "RMSNormalization",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        let x = vec![Dim::Symbolic(SymbolId(0)), Dim::Static(576)];
        let check = |node: &Node, scale| {
            Spec::parse(node, 29)?.check_inputs(
                &[x.clone(), static_shape([scale])],
                &[DataType::Float32; 2],
                &[TensorLayout::contiguous(), TensorLayout::contiguous()],
            )
        };
        assert!(check(&node, 576).is_ok());
        assert!(
            check(&node, 512)
                .unwrap_err()
                .to_string()
                .contains("matching vector")
        );
        node.attributes.insert("axis".into(), Attribute::Int(1));
        assert!(check(&node, 576).is_ok());
        node.attributes.insert("axis".into(), Attribute::Int(0));
        assert!(
            check(&node, 576)
                .unwrap_err()
                .to_string()
                .contains("final axis")
        );
        node.attributes
            .insert("stash_type".into(), Attribute::Int(11));
        assert!(
            check(&node, 576)
                .unwrap_err()
                .to_string()
                .contains("stash_type")
        );
        assert!(Spec::parse(&node, 23).is_err());
    }
}
