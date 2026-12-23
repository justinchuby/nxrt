//! Device-resident ONNX Gather with a scalar validation status.

use std::{
    ffi::c_void,
    sync::{Arc, LazyLock, Mutex},
};

use nxrt_ep_api::{
    EpError, Kernel, Result, TensorMetadata, TensorMut, TensorView,
    device_recording::{DeviceRecording, DeviceRecordingKernel, ReplayIndexAxis},
};
use nxrt_ep_ops::gather::device::{SOURCE as DEVICE_SOURCE, Spec, THREADS};
use nxrt_ir::{DataType, DeviceId, Dim, Graph, Node};

use crate::hip::{GraphApi, HipDevice, HipKernel, InvocationGraph, StatusFlag, ptr_arg};

pub(crate) static SOURCE: LazyLock<String> = LazyLock::new(|| format!("{DEVICE_SOURCE}\0"));
pub(crate) static RETAINED_SOURCE: LazyLock<String> =
    LazyLock::new(|| format!("{DEVICE_SOURCE}\n{}\0", include_str!("retained_gather.hip")));

pub(crate) use nxrt_ep_ops::gather::device::matches;

fn unavailable(reason: &str) -> EpError {
    EpError::KernelFailed(format!("AMD retained Gather: {reason}"))
}

pub(crate) fn replay_spec(graph: &Graph, node: &Node, opset: u64) -> Result<(Spec, usize)> {
    let spec = Spec::parse(node, opset)?;
    let ([Some(data), Some(indices)], [Some(result)]) = (node.inputs(), node.outputs()) else {
        return Err(unavailable(
            "bind data, signed Host indices and one private output",
        ));
    };
    if node.has_runtime_artifact()
        || !graph.outputs().contains(data)
        || graph.value(*data).producer().is_none()
        || !graph.inputs().contains(indices)
        || graph.initializer(*indices).is_some()
        || graph.value(*indices).producer().is_some()
        || graph.outputs().contains(result)
        || graph.uses(*result).is_empty()
        || node
            .attr("axis")
            .and_then(nxrt_ir::Attribute::as_int)
            .and_then(|axis| nxrt_ir::try_resolve_axis(axis, 3))
            != Some(1)
    {
        return Err(unavailable(
            "select axis 1 from an earlier public Device result, with a direct signed Host index input and a live private result",
        ));
    }
    let [data, indices, result] = [data, indices, result].map(|id| graph.value(*id));
    spec.admit(
        &[data.shape().to_vec(), indices.shape().to_vec()],
        &[data.dtype(), indices.dtype()],
        &[data.layout.clone(), indices.layout.clone()],
    )?;
    let [Dim::Static(1), sequence, Dim::Static(width)] = data.shape() else {
        return Err(unavailable(
            "use dense FP32 activation geometry [1, S, W] with known W",
        ));
    };
    if *sequence == Dim::Static(0)
        || *width == 0
        || data.dtype() != DataType::Float32
        || indices.dtype() != DataType::Int64
        || indices.shape() != [Dim::Static(1)]
        || result.dtype() != DataType::Float32
        || result.shape() != [Dim::Static(1), Dim::Static(1), Dim::Static(*width)]
        || !(result.layout.strides.is_none() || result.layout.is_contiguous(&[1, 1, *width]))
    {
        return Err(unavailable(
            "bind one INT64 [1] index and a dense FP32 [1, 1, W] result from a positive logical sequence extent",
        ));
    }
    Ok((spec, *width))
}

pub(crate) struct RetainedGather {
    pub(crate) spec: Spec,
    pub(crate) kernel: Arc<HipKernel>,
    pub(crate) device: DeviceId,
    pub(crate) graph_api: GraphApi,
    pub(crate) width: usize,
}

impl Kernel for RetainedGather {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let [data, indices] = inputs else {
            return Err(unavailable("bind data and signed Host index metadata"));
        };
        if !data.present
            || !indices.present
            || data.dtype != DataType::Float32
            || indices.dtype != DataType::Int64
            || indices.shape != [1]
            || !matches!(data.shape, [1, rows, width] if *rows != 0 && *width == self.width)
        {
            return Err(unavailable(
                "bind FP32 [1, S, W] and INT64 [1] at the compiled geometry",
            ));
        }
        Ok(Some(vec![vec![1, 1, self.width]]))
    }

    fn device_recording(&self) -> Option<&dyn DeviceRecordingKernel> {
        Some(self)
    }

    fn execute(&self, _inputs: &[TensorView<'_>], _outputs: &mut [TensorMut<'_>]) -> Result<()> {
        Err(unavailable(
            "prepare a retained Native replay with the exact logical index seal",
        ))
    }
}

impl DeviceRecordingKernel for RetainedGather {
    fn index_output_axis(&self) -> Option<ReplayIndexAxis> {
        Some(ReplayIndexAxis {
            data: 0,
            indices: 1,
            axis: 1,
            onnx_dtype: DataType::Int64.to_onnx(),
        })
    }

    fn begin_recording(&self, stream: std::num::NonZeroUsize) -> Result<Box<dyn DeviceRecording>> {
        InvocationGraph::for_partition(&self.kernel, self.graph_api, stream)
    }

    unsafe fn record(
        &self,
        recording: &mut dyn DeviceRecording,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
    ) -> Result<()> {
        let recording = InvocationGraph::from_recording(recording)?;
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(unavailable(
                "bind data, signed Host indices and one scratch output",
            ));
        };
        if !recording.is_retained()
            || data.dtype != DataType::Float32
            || !matches!(data.shape, [1, rows, width] if *rows != 0 && *width == self.width)
            || indices.dtype != DataType::Int64
            || indices.shape != [1]
        {
            return Err(unavailable(
                "bind the sealed retained plan's FP32 [1, S, W] and INT64 [1]",
            ));
        }
        let mut geometry = self.spec.bind(data, indices, output, self.device)?;
        let mut src = data.data_ptr::<c_void>();
        let mut ids = indices.data_ptr::<c_void>();
        let mut dst = output.data_ptr_mut::<c_void>();
        if !src.addr().is_multiple_of(align_of::<f32>())
            || !ids.addr().is_multiple_of(align_of::<i64>())
            || !dst.addr().is_multiple_of(align_of::<f32>())
        {
            return Err(unavailable(
                "bind naturally aligned FP32 data/output and INT64 indices",
            ));
        }
        let blocks = geometry.blocks();
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut ids),
            ptr_arg(&mut dst),
            ptr_arg(&mut geometry.extent),
            ptr_arg(&mut geometry.inner),
        ];
        // SAFETY: Native verified the exact uploaded bytes against this view's
        // logical extent. Bind checked disjoint views retained by the graph fence.
        unsafe {
            self.kernel.record_graph_node(
                recording,
                "retained axis-1 Gather",
                blocks,
                THREADS,
                &mut args,
            )
        }
    }
}

pub(crate) struct Gather {
    spec: Spec,
    kernel: Arc<HipKernel>,
    device: DeviceId,
    status: Mutex<StatusFlag>,
}

impl Gather {
    pub(crate) fn new(
        spec: Spec,
        kernel: Arc<HipKernel>,
        hip: Arc<HipDevice>,
        device: DeviceId,
    ) -> Result<Self> {
        Ok(Self {
            spec,
            kernel,
            device,
            status: Mutex::new(StatusFlag::new(hip)?),
        })
    }
}

impl Kernel for Gather {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "AMD GPU Gather: bind data, indices and one output".into(),
            ));
        };
        let mut geometry = self.spec.bind(data, indices, output, self.device)?;
        if geometry.selected == 0 {
            return Ok(());
        }
        let mut flag = self.status.lock().map_err(|_| {
            EpError::KernelFailed(
                "AMD GPU Gather: validation status lock was poisoned; rebuild the session".into(),
            )
        })?;
        let mut status = flag.reset()?;
        let mut src = data.data_ptr::<c_void>();
        let mut ids = indices.data_ptr::<c_void>();
        let mut dst = output.data_ptr_mut::<c_void>();
        let blocks = geometry.blocks();
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut ids),
            ptr_arg(&mut dst),
            ptr_arg(&mut geometry.extent),
            ptr_arg(&mut geometry.inner),
            ptr_arg(&mut geometry.selected),
            ptr_arg(&mut geometry.elements),
            ptr_arg(&mut geometry.data_bytes),
            ptr_arg(&mut geometry.index_bytes),
            ptr_arg(&mut status),
        ];
        // SAFETY: binding validation checks extents and disjoint buffers; the
        // kernel checks indices before reading data, and the launch is synchronous.
        unsafe { self.kernel.launch(blocks, THREADS, &mut args) }?;
        geometry.check_status(flag.is_set()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId};

    #[test]
    fn retained_gather_requires_the_public_source_and_actual_one_index_geometry() {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let seq = graph.intern_symbol("query");
        let input = graph.create_value(DataType::Float32, vec![1.into(), seq.into(), 64.into()]);
        let data = graph.create_value(DataType::Float32, vec![1.into(), seq.into(), 64.into()]);
        let index = graph.create_value(DataType::Int64, vec![1.into()]);
        let out = graph.create_value(DataType::Float32, vec![1.into(), 1.into(), 64.into()]);
        let visible = graph.create_value(DataType::Float32, vec![1.into(), 1.into(), 64.into()]);
        graph.set_inputs(vec![input, index]);
        graph.set_outputs(vec![data, visible]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(input)],
            vec![data],
        ));
        let mut select = Node::new(
            NodeId(0),
            "Gather",
            vec![Some(data), Some(index)],
            vec![out],
        );
        select.attributes.insert("axis".into(), Attribute::Int(-2));
        let select = graph.insert_node(select);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(out)],
            vec![visible],
        ));
        assert_eq!(replay_spec(&graph, graph.node(select), 29).unwrap().1, 64);
        let error = |g: &Graph| {
            replay_spec(g, g.node(select), 29)
                .err()
                .unwrap()
                .to_string()
        };
        let mut private = graph.clone();
        private.set_outputs(vec![visible]);
        assert!(error(&private).contains("earlier public Device result"));
        let mut wrong_axis = graph.clone();
        wrong_axis
            .node_mut(select)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(0));
        assert!(error(&wrong_axis).contains("select axis 1"));
        let mut wrong_index = graph.clone();
        wrong_index.value_mut(index).set_dtype(DataType::Int32);
        assert!(error(&wrong_index).contains("one INT64 [1] index"));
        let mut wrong_extent = graph;
        wrong_extent.value_mut(out).set_dim(1, seq.into());
        assert!(error(&wrong_extent).contains("[1, 1, W]"));
    }
}
