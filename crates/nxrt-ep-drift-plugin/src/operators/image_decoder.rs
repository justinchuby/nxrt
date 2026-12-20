//! Decode compressed image inputs on the host before device graph execution.

use nxrt_ep_api::{
    EpError, Kernel, KernelSizedOutput, Result, TensorMut, TensorView,
    resources::KernelExecutionContext,
};
use nxrt_ep_ops::image_decoder::decode;
use nxrt_ir::{DataType, Graph, Node, image_decoder::PixelFormat};

pub(super) struct DecodeImage(PixelFormat);

pub(super) fn claim(node: &Node, graph: &Graph, opset: u64) -> Option<DecodeImage> {
    if !node.is_default_domain() || node.op_type != "ImageDecoder" || opset < 20 {
        return None;
    }
    if node.attributes.keys().any(|name| name != "pixel_format") {
        return None;
    }
    let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
        return None;
    };
    if graph.value(*input).dtype() != DataType::Uint8
        || graph.value(*output).dtype() != DataType::Uint8
    {
        return None;
    }
    let format = PixelFormat::from_node(node).ok()?;
    let output = graph.value(*output);
    // Match MLX's claim contract while preserving unknown-rank outputs.
    if graph.value(*input).rank().is_some_and(|rank| rank != 1)
        || output.rank().is_some_and(|rank| rank != 3)
        || matches!(output.shape().get(2), Some(nxrt_ir::Dim::Static(c)) if *c != format.channels())
    {
        return None;
    }
    Some(DecodeImage(format))
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift ImageDecoder: {reason}"))
}

impl Kernel for DecodeImage {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> Result<()> {
        Err(failure(
            "use kernel-sized outputs for runtime image dimensions",
        ))
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested_outputs: &[bool],
        _: KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        let [input] = inputs else {
            return Err(failure("expected one encoded UINT8 input"));
        };
        let [len] = input.shape else {
            return Err(failure("encoded input must be rank 1"));
        };
        if requested_outputs != [true]
            || input.is_absent()
            || !input.is_contiguous()
            || !input.device.is_host_accessible()
            || input.dtype != DataType::Uint8
        {
            return Err(failure(
                "expected a dense host UINT8 byte stream and one output",
            ));
        }
        input.validate()?;
        let bytes = if *len == 0 {
            &[]
        } else {
            // SAFETY: validated dense host UINT8 storage holds len readable bytes.
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), *len) }
        };
        Ok(vec![Some(decode(bytes, self.0)?)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{NodeId, static_shape};

    #[test]
    fn image_claim_requires_byte_stream_and_hwc_channels() {
        let mut graph = Graph::new();
        let input = graph.create_named_value("encoded", DataType::Uint8, static_shape([12]));
        let output = graph.create_named_value("output", DataType::Uint8, static_shape([2, 2, 3]));
        let node = Node::new(NodeId(0), "ImageDecoder", vec![Some(input)], vec![output]);
        assert!(claim(&node, &graph, 20).is_some());
        graph.value_mut(output).set_shape(static_shape([2, 2, 1]));
        assert!(claim(&node, &graph, 20).is_none());
        graph.value_mut(output).set_shape(static_shape([2, 2, 3]));
        graph.value_mut(input).set_shape(static_shape([2, 6]));
        assert!(claim(&node, &graph, 20).is_none());
    }
}
