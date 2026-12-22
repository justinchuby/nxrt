use std::sync::Arc;

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, DeviceId, Dim, Graph, Node, TensorData, ValueId, WeightRef};

use crate::hip::{HipDevice, overlaps};

pub(crate) fn matches(node: &Node) -> bool {
    node.is_default_domain() && node.op_type == "Unsqueeze"
}

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("AMD GPU opset-29 Unsqueeze: {reason}"))
}

/// Evidence for the exact immutable input that the region runner binds.
pub(crate) struct AxesProof {
    input: ValueId,
    literal: Arc<TensorData>,
    axes: Vec<i64>,
}

impl AxesProof {
    pub(crate) fn from_graph(graph: &Graph, node: &Node) -> Result<Self> {
        let [Some(_), Some(input)] = node.inputs() else {
            return Err(invalid("bind data and immutable axes"));
        };
        let Some(WeightRef::Inline(literal)) = graph.initializers().get(input) else {
            return Err(invalid(
                "private region lowering must supply an inline axes initializer",
            ));
        };
        if !graph.is_constant_initializer(*input)
            || literal.dtype != DataType::Int64
            || literal.dims.len() != 1
            || literal.checked_expected_bytes() != Some(literal.data.len())
        {
            return Err(invalid("axes must be immutable, dense rank-one Int64 data"));
        }
        let axes = literal
            .data
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().expect("one Int64 element")))
            .collect();
        let proof = Self {
            input: *input,
            literal: literal.clone(),
            axes,
        };
        proof.check(graph, node)?;
        Ok(proof)
    }

    pub(crate) fn for_node(node: &Node, opset: u64) -> Result<&Self> {
        let Some(proof) = node.runtime_artifact::<Self>() else {
            return Err(invalid(
                "axes are not proven by a private AMD Device region",
            ));
        };
        if !matches(node)
            || opset != crate::ONNX_OPSET
            || !node.overload.is_empty()
            || !node.attributes.is_empty()
            || !matches!(node.inputs(), [Some(_), Some(axes)] if *axes == proof.input)
            || !matches!(node.outputs(), [Some(_)])
        {
            return Err(invalid(
                "preserve the proven opset-29 schema and axes input",
            ));
        }
        Ok(proof)
    }

    pub(crate) fn check(&self, graph: &Graph, node: &Node) -> Result<()> {
        let ([Some(data), Some(axes)], [Some(output)]) = (node.inputs(), node.outputs()) else {
            return Err(invalid("bind two inputs and one output"));
        };
        if *axes != self.input
            || !graph.is_constant_initializer(*axes)
            || !matches!(graph.initializers().get(axes), Some(WeightRef::Inline(tensor)) if Arc::ptr_eq(tensor, &self.literal))
        {
            return Err(invalid(
                "axes storage changed after lowering; recompute the region proof",
            ));
        }
        let data = graph.value(*data);
        let output = graph.value(*output);
        let Some(shape) = data.tensor_shape() else {
            return Err(invalid("declare a ranked data input"));
        };
        let expected = nxrt_ir::shape_transform::unsqueeze(shape, &self.axes, Dim::Static(1))
            .map_err(invalid)?;
        if output.tensor_shape() != Some(&expected)
            || data
                .tensor_dtype()
                .is_none_or(|dtype| dtype.byte_size() == 0 || dtype.is_sub_byte())
            || data.tensor_dtype() != output.tensor_dtype()
            || data.layout.strides.is_some()
            || output.layout.strides.is_some()
        {
            return Err(invalid(
                "bind dense input and output with the proven shape and equal fixed-width dtypes",
            ));
        }
        Ok(())
    }

    pub(crate) fn compile(&self, hip: Arc<HipDevice>, device: DeviceId) -> Box<dyn Kernel> {
        Box::new(Unsqueeze {
            hip,
            device,
            axes: self.axes.clone(),
        })
    }
}

struct Unsqueeze {
    hip: Arc<HipDevice>,
    device: DeviceId,
    axes: Vec<i64>,
}

impl Kernel for Unsqueeze {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let ([data, axes], [output]) = (inputs, outputs) else {
            return Err(invalid("bind data, sealed axes, and one destination"));
        };
        let expected =
            nxrt_ir::shape_transform::unsqueeze(data.shape, &self.axes, 1).map_err(invalid)?;
        if data.dtype.byte_size() == 0
            || data.dtype.is_sub_byte()
            || axes.dtype != DataType::Int64
            || axes.shape != [self.axes.len()]
            || output.dtype != data.dtype
            || output.shape != expected
            || [data.device, axes.device, output.device] != [self.device; 3]
            || !data.is_contiguous()
            || !axes.is_contiguous()
            || !output.is_contiguous()
            || data.is_absent()
            || axes.is_absent()
            || output.is_absent()
        {
            return Err(invalid(
                "bind the admitted tensor shapes, dtypes and layout on the selected HIP device",
            ));
        }

        #[cfg(test)]
        mod tests {
            use super::*;
            use nxrt_ir::{NodeId, static_shape};

            #[test]
            fn axes_proof_rejects_replaced_storage_and_wrong_output_shape() {
                let mut graph = Graph::new();
                let input = graph.create_value(DataType::Float32, static_shape([2]));
                let axes = graph.create_value(DataType::Int64, static_shape([1]));
                let output = graph.create_value(DataType::Float32, static_shape([1, 2]));
                let initializer = || {
                    WeightRef::Inline(Arc::new(TensorData::from_raw(
                        DataType::Int64,
                        vec![1],
                        0_i64.to_le_bytes().to_vec(),
                    )))
                };
                graph.set_initializer(axes, initializer());
                let node = graph.insert_node(Node::new(
                    NodeId(0),
                    "Unsqueeze",
                    vec![Some(input), Some(axes)],
                    vec![output],
                ));
                let proof = AxesProof::from_graph(&graph, graph.node(node)).unwrap();
                graph.set_initializer(axes, initializer());
                assert!(
                    proof
                        .check(&graph, graph.node(node))
                        .unwrap_err()
                        .to_string()
                        .contains("storage changed")
                );
                graph.value_mut(output).set_shape(static_shape([2, 1]));
                assert!(AxesProof::from_graph(&graph, graph.node(node)).is_err());
            }
        }
        data.validate()?;
        axes.validate()?;
        output.validate()?;
        let bytes = data.byte_size();
        let src = data.data_ptr();
        let dst = output.data_ptr_mut();
        if overlaps(src.addr(), bytes, dst.addr(), bytes) {
            return Err(invalid("bind disjoint data and output buffers"));
        }
        // SAFETY: this kernel is constructed only for the strict Device
        // runner. Both validated buffers stay live until its stream completes.
        unsafe { self.hip.enqueue_device_copy(src, dst, bytes) }
    }

    fn uses_workspace(&self) -> bool {
        false
    }
}
