//! Host-computed ai.onnx ImageDecoder.

use crate::engine::{MlxError, NodeDesc, TranslationContext};
use crate::registry::{ClaimResult, K_ANY_OPSET, NodeView, OpRegistration, OpRegistry};
use crate::sys::{mlx, ort};
use crate::{deny, require};
use nxrt_ir::image_decoder::PixelFormat;

const UINT8: ort::ONNXTensorElementDataType = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;

fn pixel_format(value: &str) -> Result<PixelFormat, MlxError> {
    match value {
        "RGB" => Ok(PixelFormat::Rgb),
        "BGR" => Ok(PixelFormat::Bgr),
        "Grayscale" => Ok(PixelFormat::Grayscale),
        _ => Err(format!(
            "pixel_format must be RGB, BGR, or Grayscale (got {value:?})"
        )),
    }
}

fn image_decoder_op(ctx: &mut TranslationContext, n: &NodeDesc) -> Result<(), MlxError> {
    let input = ctx.resolve(&n.inputs[0])?;
    let input = ctx.contiguous_eval(input)?;
    let len = ctx.size_of(input);
    let format = pixel_format(
        n.strings
            .get("pixel_format")
            .map(String::as_str)
            .unwrap_or("RGB"),
    )?;
    let bytes = if len == 0 {
        &[]
    } else {
        let data = ctx.host_ptr(input);
        if data.is_null() || len > isize::MAX as usize {
            return Err(format!(
                "ImageDecoder cannot read {len} bytes. Supply a contiguous UINT8 input."
            ));
        }
        // SAFETY: the claim requires rank-one UINT8. The evaluated contiguous
        // array remains live in this translation context through the decode.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let decoded = nxrt_ep_ops::image_decoder::decode(bytes, format).map_err(|e| e.to_string())?;
    // The shared decoder caps both axes below i32::MAX and returns HWC.
    let shape = decoded.shape.iter().map(|&v| v as i32).collect::<Vec<_>>();
    let out = ctx.from_host(
        decoded.bytes.as_ptr().cast(),
        &shape,
        mlx::mlx_dtype__MLX_UINT8,
    );
    ctx.bind(&n.outputs[0], out);
    Ok(())
}

fn image_decoder_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "expects 1 input and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (input, output) = match (node.input_info(0), node.output_info(0)) {
        (Some(input), Some(output)) => (input, output),
        _ => deny!("missing tensor type/shape info on input or output"),
    };
    require!(
        input.dtype == UINT8 && input.shape.len() == 1,
        "input must be a rank-1 uint8 tensor, got {} shape {:?}",
        crate::registry::ort_dtype_name(input.dtype),
        input.shape
    );
    require!(
        output.dtype == UINT8 && output.shape.len() == 3,
        "output must be a rank-3 uint8 HWC tensor, got {} shape {:?}",
        crate::registry::ort_dtype_name(output.dtype),
        output.shape
    );
    require!(
        !node.has_attr("pixel_format") || node.attr_type("pixel_format") == ort::ORT_OP_ATTR_STRING,
        "pixel_format must be a string"
    );
    let pixel_format_name = node.string_attr("pixel_format", "RGB");
    let channels = pixel_format(&pixel_format_name)?.channels() as i64;
    require!(
        output.shape[2] < 0 || output.shape[2] == channels,
        "output channel dimension must be {channels} for {pixel_format_name}, got {}",
        output.shape[2]
    );
    Ok(())
}

pub fn register(registry: &mut OpRegistry) {
    registry.register_shapeless(OpRegistration {
        semantic_state: crate::registry::SemanticState::Unknown,
        domain: "",
        op_type: "ImageDecoder",
        min_opset: 20,
        max_opset: K_ANY_OPSET,
        handler: image_decoder_op,
        claim: image_decoder_claim,
    });
}
