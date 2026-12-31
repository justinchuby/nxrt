//! Native AMD GPU execution through HIP and MIGraphX on Linux.

#[cfg(all(
    feature = "fusion-ablation",
    any(
        target_os = "linux",
        all(test, target_os = "macos", target_arch = "aarch64")
    )
))]
pub mod fusion;

#[cfg(target_os = "linux")]
mod argmax;
#[cfg(any(
    target_os = "linux",
    all(test, target_os = "macos", target_arch = "aarch64")
))]
mod attention;
#[cfg(any(
    target_os = "linux",
    all(test, target_os = "macos", target_arch = "aarch64")
))]
mod cache_attention;
#[cfg(any(
    target_os = "linux",
    all(test, target_os = "macos", target_arch = "aarch64")
))]
mod closed;
#[cfg(target_os = "linux")]
mod ffi;
#[cfg(any(
    target_os = "linux",
    all(test, target_os = "macos", target_arch = "aarch64")
))]
mod fp32_pair;
#[cfg(target_os = "linux")]
mod gather;
#[cfg(target_os = "linux")]
mod group_normalization;
#[cfg(target_os = "linux")]
mod hip;
#[cfg(target_os = "linux")]
mod hiprtc;
#[cfg(target_os = "linux")]
mod label_encoder;
#[cfg(target_os = "linux")]
mod matmul;
#[cfg(target_os = "linux")]
mod memory;
#[cfg(target_os = "linux")]
mod migraphx;
#[cfg(target_os = "linux")]
mod ml_feature_extractor;
#[cfg(target_os = "linux")]
mod ml_feature_vectorizer;
#[cfg(target_os = "linux")]
mod ml_linear;
#[cfg(target_os = "linux")]
mod ml_one_hot;
#[cfg(target_os = "linux")]
mod ml_preprocess;
#[cfg(target_os = "linux")]
mod packed_get_rows;
#[cfg(target_os = "linux")]
mod packed_projection;
#[cfg(target_os = "linux")]
mod pointwise;
#[cfg(target_os = "linux")]
mod provider;
#[cfg(any(
    target_os = "linux",
    all(test, target_os = "macos", target_arch = "aarch64")
))]
mod recurrent_region;
#[cfg(target_os = "linux")]
mod registration;
#[cfg(any(
    target_os = "linux",
    all(test, target_os = "macos", target_arch = "aarch64")
))]
mod residual_rms;
#[cfg(any(
    target_os = "linux",
    all(test, target_os = "macos", target_arch = "aarch64")
))]
mod rms_norm;
#[cfg(target_os = "linux")]
mod rotary_embedding;
#[cfg(any(
    target_os = "linux",
    all(test, target_os = "macos", target_arch = "aarch64")
))]
mod rotary_phase;
#[cfg(target_os = "linux")]
mod semantic_state;
#[cfg(target_os = "linux")]
mod softmax;
#[cfg(any(
    target_os = "linux",
    all(test, target_os = "macos", target_arch = "aarch64")
))]
mod swiglu;
#[cfg(target_os = "linux")]
mod tree_ensemble;
#[cfg(target_os = "linux")]
mod unsqueeze;

#[cfg(target_os = "linux")]
pub use provider::AmdGpuExecutionProvider;

/// ONNX opset supported by the native AMD GPU path.
pub const ONNX_OPSET: u64 = 29;

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn retained_projection_widths(kernel: &dyn nxrt_ep_api::Kernel) -> Option<(usize, usize)> {
    kernel
        .as_any()
        .downcast_ref::<packed_projection::Projection>()?
        .retained_widths()
}

#[cfg(target_os = "linux")]
pub(crate) fn retained_terminal_projection(
    kernel: &dyn nxrt_ep_api::Kernel,
) -> Option<(packed_projection::TerminalSource, usize)> {
    kernel
        .as_any()
        .downcast_ref::<packed_projection::Projection>()?
        .retained_terminal()
}

#[cfg(target_os = "linux")]
pub(crate) fn retained_add_spec(
    kernel: &dyn nxrt_ep_api::Kernel,
) -> Option<pointwise::RetainedAdd> {
    kernel
        .as_any()
        .downcast_ref::<pointwise::Pointwise>()?
        .retained_add_spec()
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn retained_rotary_phase_spec(
    kernel: &dyn nxrt_ep_api::Kernel,
) -> Option<(nxrt_ir::DataType, usize)> {
    kernel
        .as_any()
        .downcast_ref::<rotary_phase::RotaryPhase>()?
        .replay_width()
        .map(|width| (nxrt_ir::DataType::Float32, width))
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn retained_rotary_embedding_widths(kernel: &dyn nxrt_ep_api::Kernel) -> Option<[usize; 3]> {
    kernel
        .as_any()
        .downcast_ref::<rotary_embedding::RotaryEmbedding>()?
        .replay_widths()
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn is_retained_rms_norm(kernel: &dyn nxrt_ep_api::Kernel) -> bool {
    kernel
        .as_any()
        .downcast_ref::<rms_norm::RmsNorm>()
        .is_some_and(|norm| norm.graph_api.is_some() && norm.kernel.replay_supported())
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn retained_residual_rms_width(kernel: &dyn nxrt_ep_api::Kernel) -> Option<usize> {
    kernel
        .as_any()
        .downcast_ref::<residual_rms::ResidualRms>()?
        .replay_width()
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn retained_swiglu_width(kernel: &dyn nxrt_ep_api::Kernel) -> Option<usize> {
    let pair = kernel.as_any().downcast_ref::<fp32_pair::Fp32Pair>()?;
    (pair.op == swiglu::OP)
        .then(|| pair.replay_width())
        .flatten()
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn retained_get_rows_width(kernel: &dyn nxrt_ep_api::Kernel) -> Option<usize> {
    kernel
        .as_any()
        .downcast_ref::<packed_get_rows::GetRows>()?
        .retained_width()
}

/// Typed scope of the first retained profile: one shared BOOL scratch value
/// produced by the aggregate INT64 mask converter.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn retained_mask_dtype(kernel: &dyn nxrt_ep_api::Kernel) -> Option<nxrt_ir::DataType> {
    kernel
        .as_any()
        .downcast_ref::<cache_attention::MaskConversion>()
        .filter(|converter| converter.aggregate && converter.kernel.replay_supported())
        .map(|_| nxrt_ir::DataType::Bool)
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub struct RetainedFlashPorts {
    /// Original compiled (input, output) in K then V order.
    pub carry_pairs: [(usize, usize); 2],
    pub context_width: Option<usize>,
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn retained_flash_ports(kernel: &dyn nxrt_ep_api::Kernel) -> Option<RetainedFlashPorts> {
    let attention = kernel.as_any().downcast_ref::<attention::Attention>()?;
    let binding = attention.masked_graph.as_ref()?;
    (binding.aggregate && binding.binding == attention::MaskBinding::Converted).then_some(
        RetainedFlashPorts {
            carry_pairs: [(4, 1), (5, 2)],
            context_width: binding.context_width,
        },
    )
}

/// Whether this exact compiled kernel has no portable semantic state.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn is_stateless_kernel(kernel: &dyn nxrt_ep_api::Kernel) -> bool {
    kernel.as_any().is::<fp32_pair::Fp32Pair>()
        || kernel.as_any().is::<matmul::MatMul>()
        || kernel.as_any().is::<packed_projection::Projection>()
        || kernel.as_any().is::<packed_get_rows::GetRows>()
        || kernel.as_any().is::<attention::Attention>()
        || kernel.as_any().is::<cache_attention::MaskConversion>()
        || kernel.as_any().is::<rms_norm::RmsNorm>()
        || kernel.as_any().is::<group_normalization::GroupNorm>()
        || kernel.as_any().is::<gather::Gather>()
        || kernel.as_any().is::<gather::RetainedGather>()
        || kernel.as_any().is::<label_encoder::Lookup>()
        || kernel.as_any().is::<ml_one_hot::OneHot>()
        || kernel.as_any().is::<ml_feature_extractor::Extract>()
        || kernel.as_any().is::<ml_feature_vectorizer::Vectorize>()
        || kernel.as_any().is::<ml_linear::Linear>()
        || kernel.as_any().is::<residual_rms::ResidualRms>()
        || kernel.as_any().is::<recurrent_region::Writer>()
        || kernel
            .as_any()
            .is::<recurrent_region::paired_q8::Compiled>()
        || kernel.as_any().is::<rotary_embedding::RotaryEmbedding>()
        || kernel.as_any().is::<rotary_phase::RotaryPhase>()
        || kernel.as_any().is::<tree_ensemble::Traversal>()
        || kernel.as_any().is::<pointwise::Pointwise>()
        || kernel.as_any().is::<unsqueeze::Unsqueeze>()
        || kernel.as_any().is::<softmax::Softmax>()
        || kernel.as_any().is::<argmax::ArgMax>()
        || kernel.as_any().is::<ml_preprocess::Preprocess>()
}

#[cfg(target_os = "linux")]
enum PackedGeometry {
    Projection(packed_projection::Geometry),
    GetRows(packed_get_rows::Geometry),
}

#[cfg(target_os = "linux")]
impl PackedGeometry {
    fn classify(
        node: &nxrt_ir::Node,
        opset: u64,
        verified: Option<nxrt_ir::gguf_functions::VerifiedGgufOp>,
        retained_rows: bool,
    ) -> nxrt_ep_api::Result<Self> {
        use nxrt_ir::gguf_functions::{PACKED_GET_ROWS, VERSION, VerifiedGgufOp};
        if node.op_type == PACKED_GET_ROWS {
            if opset == VERSION as u64
                && matches!(node.inputs(), [Some(_), Some(_)])
                && matches!(node.outputs(), [Some(_)])
                && let Some(VerifiedGgufOp::PackedGetRows(spec)) = verified
            {
                let geometry = if retained_rows {
                    packed_get_rows::Geometry::from_retained_spec(spec)?
                } else {
                    packed_get_rows::Geometry::from_spec(spec)?
                };
                return Ok(Self::GetRows(geometry));
            }
            return Err(nxrt_ep_api::EpError::KernelFailed(format!(
                "AMD GPU node '{}' requires a verified canonical opset-1 pkg.gguf GetRows call with packed table, IDs, and one result on an opset-29 model",
                node.name,
            )));
        }
        packed_projection::Geometry::from_spec(node, opset, verified).map(Self::Projection)
    }

    fn from_node(node: &nxrt_ir::Node, opset: u64) -> nxrt_ep_api::Result<Self> {
        Self::classify(
            node,
            opset,
            nxrt_ir::gguf_functions::parse_verified(node),
            false,
        )
    }
}

/// Classify a canonical portable function for the native plugin's ABI.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub fn classify_packed_function(bytes: &[u8], opset: u64) -> u8 {
    classify_packed_function_for_factory(bytes, opset, false)
}

#[cfg(target_os = "linux")]
fn classify_packed_function_for_factory(bytes: &[u8], opset: u64, retained_rows: bool) -> u8 {
    use nxrt_ir::{Node, NodeId, ValueId, gguf_functions};
    use prost::Message;

    if opset != gguf_functions::VERSION as u64 {
        return 0;
    }
    let Ok(function) = nxrt_ir::onnx::FunctionProto::decode(bytes) else {
        return 0;
    };
    let mut node = Node::new(
        NodeId(0),
        &function.name,
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    node.set_domain(&function.domain);
    node.overload.clone_from(&function.overload);
    let verified = gguf_functions::parse_for_function(&node, &function);
    match PackedGeometry::classify(&node, opset, verified, retained_rows) {
        Ok(PackedGeometry::Projection(_)) => gguf_functions::PACKED_MUL_MAT_TAG,
        Ok(PackedGeometry::GetRows(_)) => gguf_functions::PACKED_GET_ROWS_TAG,
        Err(_) => 0,
    }
}
