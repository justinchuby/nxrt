use super::{
    block_quantized_compile_shape_safety, block_shape_ok, claim_quant_axis,
    gather_block_quantized_compile_shape_safety, gather_block_quantized_compile_shape_safety_for,
    matmul_integer_batched_fits, matmulnbits_compile_shape_safety_for, matmulnbits_host_values,
    quant_axis, quant_param_shape_ok,
};
use crate::registry::{CompileShapeSafety, NodeView};
use crate::sys::ort;

#[test]
fn integer_batched_workspace_is_bounded_and_checked() {
    assert!(matmul_integer_batched_fits(128, 4096, 8192));
    assert!(!matmul_integer_batched_fits(129, 4096, 8192));
    assert!(!matmul_integer_batched_fits(i32::MAX, 33025, i32::MAX));
}

#[test]
fn matmulnbits_reads_unaligned_host_scales() {
    let mut bytes = [0u8; 16];
    let offset = (0..4)
        .find(|offset| !(bytes.as_ptr() as usize + offset).is_multiple_of(4))
        .unwrap();
    bytes[offset..offset + 4].copy_from_slice(&0.1f32.to_ne_bytes());
    bytes[offset + 4..offset + 8].copy_from_slice(&(-32.0f32).to_ne_bytes());
    let values = unsafe { matmulnbits_host_values::<f32>(bytes.as_ptr().add(offset).cast(), 2) };
    assert_eq!(values.collect::<Vec<_>>(), vec![0.1, -32.0]);
}

#[test]
fn packed_dq_never_enters_capture_even_inside_a_parent() {
    use crate::engine::{NodeDesc, SubgraphDesc};
    let node = NodeDesc::new(
        "DequantizeLinear".into(),
        String::new(),
        29,
        CompileShapeSafety::EagerOnly {
            reason: "packed Q/DQ keeps logical ONNX metadata separate from byte storage",
        },
    );
    assert!(!crate::compiled::decode_enabled(
        false,
        std::slice::from_ref(&node)
    ));
    assert!(!crate::compiled::general_enabled(
        false,
        std::slice::from_ref(&node)
    ));
    let attention = NodeDesc::new(
        "GroupQueryAttention".into(),
        "com.microsoft".into(),
        1,
        CompileShapeSafety::Shapeless,
    );
    assert!(!crate::compiled::prefill_enabled(
        false,
        &[attention, node.clone()]
    ));
    let mut parent = NodeDesc::new(
        "If".into(),
        String::new(),
        29,
        CompileShapeSafety::Shapeless,
    );
    parent.subgraphs.push(SubgraphDesc {
        local_initializer_names: Vec::new(),
        attr_name: "then_branch".into(),
        input_names: vec![],
        output_names: vec![],
        nodes: vec![node],
    });
    assert!(!crate::compiled::decode_enabled(
        false,
        std::slice::from_ref(&parent)
    ));
    assert!(!crate::compiled::general_enabled(false, &[parent]));
}

#[test]
fn block_quantized_matmul_is_shapeless_only_without_trim_slice() {
    assert!(block_quantized_compile_shape_safety(64, 32).allows_shapeless());
    assert!(!block_quantized_compile_shape_safety(48, 32).allows_shapeless());
    assert!(!block_quantized_compile_shape_safety(0, 32).allows_shapeless());
}

#[test]
fn matmulnbits_preserves_common_decode_forms_but_rejects_pad_and_trim() {
    assert!(
        matmulnbits_compile_shape_safety_for(4096, 32, 4, false).allows_shapeless(),
        "ordinary symmetric int4 decode must remain shapeless-compiled"
    );
    assert!(!matmulnbits_compile_shape_safety_for(65, 32, 4, false).allows_shapeless());
    assert!(matches!(
        matmulnbits_compile_shape_safety_for(96, 32, 4, true),
        CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_SLICE_SHAPE_REASON
        }
    ));
    assert!(matmulnbits_compile_shape_safety_for(128, 32, 4, true).allows_shapeless());
    assert!(matmulnbits_compile_shape_safety_for(96, 32, 8, true).allows_shapeless());
}

#[test]
fn gather_block_quantized_rejects_only_zero_point_trim_forms() {
    assert!(
        gather_block_quantized_compile_shape_safety_for(256, 0, 128, 4, false).allows_shapeless()
    );
    assert!(
        gather_block_quantized_compile_shape_safety_for(256, 2, 128, 4, true).allows_shapeless()
    );
    assert!(
        !gather_block_quantized_compile_shape_safety_for(192, 2, 128, 4, true).allows_shapeless()
    );
    assert!(
        gather_block_quantized_compile_shape_safety_for(256, 2, 128, 8, true).allows_shapeless()
    );
    assert!(
        !gather_block_quantized_compile_shape_safety_for(256, 3, 128, 8, true).allows_shapeless()
    );
    assert!(gather_block_quantized_compile_shape_safety_for(64, 1, 64, 2, true).allows_shapeless());
}

#[test]
fn gather_block_quantized_omitted_block_size_keeps_asymmetric_form_shapeless() {
    static DATA_SHAPE: [i64; 2] = [2, 128];
    static ZERO_POINTS_SHAPE: [i64; 2] = [2, 1];

    // Shape arrays stand in for opaque ORT handles; these callbacks only read their dimensions.
    unsafe extern "C" fn num_inputs(
        _: *const ort::OrtNode,
        out: *mut usize,
    ) -> *mut ort::OrtStatus {
        unsafe { *out = 4 };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn inputs(
        _: *const ort::OrtNode,
        out: *mut *const ort::OrtValueInfo,
        _: usize,
    ) -> *mut ort::OrtStatus {
        unsafe {
            *out = DATA_SHAPE.as_ptr().cast();
            *out.add(1) = std::ptr::null();
            *out.add(2) = std::ptr::null();
            *out.add(3) = ZERO_POINTS_SHAPE.as_ptr().cast();
        }
        std::ptr::null_mut()
    }

    unsafe extern "C" fn type_info(
        value: *const ort::OrtValueInfo,
        out: *mut *const ort::OrtTypeInfo,
    ) -> *mut ort::OrtStatus {
        unsafe { *out = value.cast() };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn onnx_type(
        _: *const ort::OrtTypeInfo,
        out: *mut ort::ONNXType,
    ) -> *mut ort::OrtStatus {
        unsafe { *out = ort::ONNX_TYPE_TENSOR };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn tensor_info(
        info: *const ort::OrtTypeInfo,
        out: *mut *const ort::OrtTensorTypeAndShapeInfo,
    ) -> *mut ort::OrtStatus {
        unsafe { *out = info.cast() };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn element_type(
        _: *const ort::OrtTensorTypeAndShapeInfo,
        out: *mut ort::ONNXTensorElementDataType,
    ) -> *mut ort::OrtStatus {
        unsafe { *out = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn rank(
        _: *const ort::OrtTensorTypeAndShapeInfo,
        out: *mut usize,
    ) -> *mut ort::OrtStatus {
        unsafe { *out = 2 };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn dimensions(
        info: *const ort::OrtTensorTypeAndShapeInfo,
        out: *mut i64,
        count: usize,
    ) -> *mut ort::OrtStatus {
        unsafe { std::ptr::copy_nonoverlapping(info.cast::<i64>(), out, count) };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn absent_attribute(
        _: *const ort::OrtNode,
        _: *const std::ffi::c_char,
        out: *mut *const ort::OrtOpAttr,
    ) -> *mut ort::OrtStatus {
        unsafe { *out = std::ptr::null() };
        std::ptr::null_mut()
    }

    unsafe extern "C" fn input_name(
        _: *const ort::OrtValueInfo,
        out: *mut *const std::ffi::c_char,
    ) -> *mut ort::OrtStatus {
        unsafe { *out = c"zero_points".as_ptr() };
        std::ptr::null_mut()
    }

    let mut api: ort::OrtApi = unsafe { std::mem::zeroed() };
    api.Node_GetNumInputs = Some(num_inputs);
    api.Node_GetInputs = Some(inputs);
    api.GetValueInfoTypeInfo = Some(type_info);
    api.GetOnnxTypeFromTypeInfo = Some(onnx_type);
    api.CastTypeInfoToTensorInfo = Some(tensor_info);
    api.GetTensorElementType = Some(element_type);
    api.GetDimensionsCount = Some(rank);
    api.GetDimensions = Some(dimensions);
    api.Node_GetAttributeByName = Some(absent_attribute);
    api.GetValueInfoName = Some(input_name);
    let node = NodeView::new(&api, std::ptr::null());

    assert!(gather_block_quantized_compile_shape_safety(&node).allows_shapeless());
}

#[test]
fn quantize_linear_block_shapes_follow_the_opset_24_contract() {
    // A final partial block is valid: three scales, replicated by two, cover an axis of five.
    assert!(block_shape_ok(&[2, 5], &[2, 3], 1, 2));
    assert!(quant_param_shape_ok(&[2, 5], &[2, 3], 1, 2));

    // The interval is exact: two scales cannot cover five values in blocks of two, while
    // three scales in blocks of three leaves an unused middle-scale block.
    assert!(!block_shape_ok(&[2, 5], &[2, 2], 1, 2));
    assert!(!block_shape_ok(&[2, 5], &[2, 3], 1, 3));
    assert!(!block_shape_ok(&[2, 5], &[1, 3], 1, 2));
}

#[test]
fn quantize_linear_axis_and_granularity_reject_ambiguous_forms() {
    assert_eq!(quant_axis(3, -1), Some(2));
    assert_eq!(quant_axis(3, -3), Some(0));
    assert_eq!(quant_axis(3, -4), None);
    assert_eq!(quant_axis(3, 3), None);

    assert!(quant_param_shape_ok(&[2, 3], &[], 1, 0));
    assert!(quant_param_shape_ok(&[2, 3], &[3], 1, 0));
    assert!(!quant_param_shape_ok(&[2, 3], &[2], 1, 0));
    assert!(quant_param_shape_ok(&[3], &[3], 0, 0));
    assert!(quant_param_shape_ok(&[3], &[1], 0, 0));
    assert!(quant_param_shape_ok(&[], &[], 0, 0));
    assert_eq!(claim_quant_axis(0, 1, &[]), Some(0));
    assert_eq!(claim_quant_axis(1, 1, &[]), Some(0));
    assert_eq!(claim_quant_axis(1, 1, &[1]), Some(0));
    assert_eq!(claim_quant_axis(1, 1, &[3]), None);
}
