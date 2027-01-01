use super::*;

pub(super) fn quantize_linear_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (2..=3).contains(&nin) && node.num_outputs() >= 1,
        "expects 2 or 3 inputs and at least one output"
    );
    let (x, s, o) = match (node.input_info(0), node.input_info(1), node.output_info(0)) {
        (Some(x), Some(s), Some(o)) => (x, s, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_float(x.dtype) && x.dtype != ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 {
        deny!(
            "input dtype must be float32, float16, bfloat16, or int32; got {}",
            crate::registry::ort_dtype_name(x.dtype),
        );
    }
    if !is_float(s.dtype) && s.dtype != ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 {
        deny!(
            "scale dtype must be float32, float16, bfloat16, or int32; got {}",
            crate::registry::ort_dtype_name(s.dtype)
        );
    }
    let fp8 = o.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN;
    if fp8 {
        require!(
            is_float(x.dtype)
                && s.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                && s.shape.iter().product::<i64>() == 1
                && node.int_attr("block_size", 0) == 0
                && node.int_attr("saturate", 1) == 1
                && matches!(node.int_attr("precision", 0), 0 | 1),
            "FP8 QuantizeLinear requires opset >=19, scalar FP32 scale/precision, E4M3FN and saturate=1"
        );
    } else if !is_quant_output(o.dtype) {
        deny!(
            "output dtype {} must be int8, uint8, int16, uint16, or scalar saturated E4M3FN",
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    let axis = match claim_quant_axis(x.shape.len(), node.int_attr("axis", 1), &s.shape) {
        Some(axis) => axis,
        None => deny!(
            "axis must be within [-rank, rank-1] for rank {}",
            x.shape.len()
        ),
    };
    let block_size = node.int_attr("block_size", 0);
    if !quant_param_shape_ok(&x.shape, &s.shape, axis, block_size) {
        deny!(
            "scale shape {:?} is invalid for input {:?}, axis {axis}, block_size {block_size}",
            s.shape,
            x.shape
        );
    }
    let precision = node.int_attr("precision", 0);
    let precision_type = if precision == 0 {
        s.dtype
    } else {
        precision as _
    };
    if !is_float(precision_type) {
        deny!("precision must be float32, float16, or bfloat16");
    }
    if !output_dtype_matches(node, o.dtype) {
        deny!(
            "output_dtype does not match output dtype {}",
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    if node.input_present(2) {
        match node.input_info(2) {
            Some(z)
                if z.dtype == o.dtype
                    && z.shape == s.shape
                    && quant_param_shape_ok(&x.shape, &z.shape, axis, block_size) => {}
            _ => deny!(
                "zero_point must match output dtype {} and scale shape",
                crate::registry::ort_dtype_name(o.dtype)
            ),
        }
    } else if node.int_attr("output_dtype", 0) == 0
        && o.dtype != ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
    {
        deny!("without zero_point, output_dtype must be set unless output is uint8");
    }
    Ok(())
}

pub(super) fn dequantize_linear_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (2..=3).contains(&nin) && node.num_outputs() >= 1,
        "expects 2 or 3 inputs and at least one output"
    );
    let (x, s, o) = match (node.input_info(0), node.input_info(1), node.output_info(0)) {
        (Some(x), Some(s), Some(o)) => (x, s, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_dequant_input(x.dtype) || !is_float(s.dtype) || !is_float(o.dtype) {
        deny!(
            "input dtype {} must be int4, uint4, int8, uint8, int16, uint16, int32, or float8; scale/output must be float32, float16, or bfloat16 (got {} -> {})",
            crate::registry::ort_dtype_name(x.dtype),
            crate::registry::ort_dtype_name(s.dtype),
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    if super::super::float8::Format::from_onnx(x.dtype).is_some() {
        require!(
            x.shape.iter().all(|&d| d <= i32::MAX as i64),
            "float8 DQ dimensions must fit int32"
        );
    }
    if packed4_signed(x.dtype).is_some() {
        require!(
            x.shape.iter().all(|&d| d <= i32::MAX as i64),
            "packed DQ dimensions must fit int32"
        );
        require!(
            x.shape.len() == o.shape.len()
                && x.shape
                    .iter()
                    .zip(&o.shape)
                    .all(|(&x, &o)| x < 0 || o < 0 || x == o),
            "packed DQ output shape must match its logical input shape"
        );
        if x.shape.iter().all(|&d| d >= 0) {
            require!(
                x.shape.contains(&0)
                    || x.shape
                        .iter()
                        .try_fold(1i64, |n, &d| n.checked_mul(d))
                        .is_some_and(|count| count <= i64::from(i32::MAX - 1)),
                "packed DQ logical element count must fit int32 unpack indexing"
            );
        }
    }
    let axis = match claim_quant_axis(x.shape.len(), node.int_attr("axis", 1), &s.shape) {
        Some(axis) => axis,
        None => deny!(
            "axis must be within [-rank, rank-1] for rank {}",
            x.shape.len()
        ),
    };
    let block_size = node.int_attr("block_size", 0);
    if !quant_param_shape_ok(&x.shape, &s.shape, axis, block_size) {
        deny!(
            "scale shape {:?} is invalid for input {:?}, axis {axis}, block_size {block_size}",
            s.shape,
            x.shape
        );
    }
    if !output_dtype_matches(node, o.dtype) {
        deny!(
            "output_dtype does not match output dtype {}",
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    if node.int_attr("output_dtype", 0) == 0 && o.dtype != s.dtype {
        deny!("without output_dtype, output dtype must match scale dtype");
    }
    if node.input_present(2) {
        match node.input_info(2) {
            Some(z)
                if z.dtype == x.dtype
                    && z.shape == s.shape
                    && quant_param_shape_ok(&x.shape, &z.shape, axis, block_size) => {}
            _ => deny!(
                "zero_point must match input dtype {} and scale shape",
                crate::registry::ort_dtype_name(x.dtype)
            ),
        }
    }
    Ok(())
}

pub(super) fn dynamic_quantize_linear_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 3,
        "expects 1 input and 3 outputs, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (x, y, sc, z) = match (
        node.input_info(0),
        node.output_info(0),
        node.output_info(1),
        node.output_info(2),
    ) {
        (Some(x), Some(y), Some(sc), Some(z)) => (x, y, sc, z),
        _ => deny!("missing tensor type/shape info on an input or output"),
    };
    require!(
        is_float(x.dtype) && is_uint8(y.dtype) && is_float(sc.dtype) && is_uint8(z.dtype),
        "input and scale must be float32; quantized output and zero point must be uint8"
    );
    Ok(())
}

pub(super) fn matmul_integer_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (2..=4).contains(&nin) && node.num_outputs() >= 1,
        "expects 2 to 4 inputs and at least one output"
    );
    let (a, b, o) = match (node.input_info(0), node.input_info(1), node.output_info(0)) {
        (Some(a), Some(b), Some(o)) => (a, b, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_int8or(a.dtype)
        || !is_int8or(b.dtype)
        || o.dtype != ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
    {
        deny!(
            "input dtypes {} and {} must be int8 or uint8, and output dtype {} must be int32",
            crate::registry::ort_dtype_name(a.dtype),
            crate::registry::ort_dtype_name(b.dtype),
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    if a.shape.len() != 2 || b.shape.len() != 2 {
        deny!("inputs must both be rank-2 matrices");
    }
    let k = a.shape[1];
    if k <= 0 || k != b.shape[0] || k > MAX_INT32_ACCUM {
        deny!("inner dimensions must match and K must be 1..={MAX_INT32_ACCUM}");
    }
    if node.input_present(2) {
        match node.input_info(2) {
            Some(z) if z.dtype == a.dtype && z.shape.len() <= 1 => {}
            _ => deny!(
                "a_zero_point must match A dtype {} and be scalar or rank-1",
                crate::registry::ort_dtype_name(a.dtype)
            ),
        }
    }
    if node.input_present(3) {
        match node.input_info(3) {
            Some(z) if z.dtype == b.dtype && z.shape.len() <= 1 => {}
            _ => deny!(
                "b_zero_point must match B dtype {} and be scalar or rank-1",
                crate::registry::ort_dtype_name(b.dtype)
            ),
        }
    }
    if k > MAX_EXACT_ACCUM {
        for (index, dtype, axis) in [(2, a.dtype, a.shape[0]), (3, b.dtype, b.shape[1])] {
            if node.input_present(index) {
                let info = node.input_info(index).expect("zero point validated above");
                require!(
                    info.dtype == dtype
                        && (info.shape.is_empty()
                            || info.shape == [1]
                            || info.shape.len() == 1
                                && (info.shape[0] == axis || info.shape[0] < 0 || axis < 0)),
                    "zero point input {index} must match its operand dtype and be scalar or match its matrix axis"
                );
            }
        }
        require!(
            a.shape[0] <= i32::MAX as i64
                && b.shape[1] <= i32::MAX as i64
                && (a.shape[0] < 0
                    || b.shape[1] < 0
                    || a.shape[0]
                        .checked_mul(b.shape[1])
                        .is_some_and(|v| v <= i32::MAX as i64)),
            "MatMulInteger output geometry must fit MLX dimensions"
        );
    }
    Ok(())
}

pub(super) fn matmul_integer_compile_shape_safety(node: &NodeView) -> CompileShapeSafety {
    let axes = [
        node.input_info(0)
            .and_then(|info| info.shape.first().copied()),
        node.input_info(1)
            .and_then(|info| info.shape.get(1).copied()),
    ];
    let static_zero_points = (2..4).all(|index| {
        !node.input_present(index)
            || (node.input_rank_known(index) == Some(true)
                && node.input_info(index).is_some_and(|info| {
                    info.shape.is_empty()
                        || info.shape == [1]
                        || axes[index - 2].is_some_and(|axis| axis > 0 && info.shape == [axis])
                }))
    });
    if !static_zero_points {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: "MatMulInteger requires live zero-point shape validation",
        }
    } else {
        CompileShapeSafety::Shapeless
    }
}

pub(super) fn conv_attrs_ok(
    node: &NodeView,
    spatial_rank: usize,
    w_shape: &[i64],
    channels: i64,
    group: i64,
) -> bool {
    if node.string_attr("auto_pad", "NOTSET") != "NOTSET" {
        return false;
    }
    if group <= 0 || channels % group != 0 || w_shape[1] != channels / group {
        return false;
    }
    if w_shape[0] % group != 0 {
        return false;
    }
    let get = |name: &str, def_len: usize, def: i64| -> Option<Vec<i64>> {
        let (present, v) = node.ints_attr(name);
        if !present {
            Some(vec![def; def_len])
        } else if v.len() == def_len {
            Some(v)
        } else {
            None
        }
    };
    let strides = match get("strides", spatial_rank, 1) {
        Some(v) => v,
        None => return false,
    };
    let dilations = match get("dilations", spatial_rank, 1) {
        Some(v) => v,
        None => return false,
    };
    let pads = match get("pads", 2 * spatial_rank, 0) {
        Some(v) => v,
        None => return false,
    };
    if strides.iter().any(|&v| v <= 0)
        || dilations.iter().any(|&v| v <= 0)
        || pads.iter().any(|&v| v < 0)
    {
        return false;
    }
    for i in 0..spatial_rank {
        if pads[i] != pads[i + spatial_rank] {
            return false; // mlx conv takes a symmetric pad only
        }
    }
    let (kpresent, kernel) = node.ints_attr("kernel_shape");
    if kpresent {
        if kernel.len() != spatial_rank {
            return false;
        }
        for i in 0..spatial_rank {
            if kernel[i] != w_shape[i + 2] {
                return false;
            }
        }
    }
    true
}

pub(super) fn conv_accum_exact(w_shape: &[i64]) -> bool {
    let mut n_acc = w_shape[1];
    for &d in &w_shape[2..] {
        n_acc *= d;
    }
    (1..=MAX_EXACT_ACCUM).contains(&n_acc)
}

pub(super) fn conv_integer_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (2..=4).contains(&nin) && node.num_outputs() == 1,
        "expects 2 to 4 inputs and 1 output"
    );
    let (x, w, o) = match (node.input_info(0), node.input_info(1), node.output_info(0)) {
        (Some(x), Some(w), Some(o)) => (x, w, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_int8or(x.dtype)
        || !is_int8or(w.dtype)
        || o.dtype != ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
    {
        deny!(
            "input dtypes {} and {} must be int8 or uint8, and output dtype {} must be int32",
            crate::registry::ort_dtype_name(x.dtype),
            crate::registry::ort_dtype_name(w.dtype),
            crate::registry::ort_dtype_name(o.dtype)
        );
    }
    if (x.shape.len() != 3 && x.shape.len() != 4) || w.shape.len() != x.shape.len() {
        deny!("input/weight must have matching rank, with input rank 3 or 4");
    }
    if !static_positive(&x.shape) || !static_positive(&w.shape) {
        deny!("input and weight shapes must be static and positive");
    }
    let spatial_rank = x.shape.len() - 2;
    let group = node.int_attr("group", 1);
    require!(
        conv_attrs_ok(node, spatial_rank, &w.shape, x.shape[1], group),
        "convolution attributes, channels, group, or kernel shape are unsupported"
    );
    require!(
        conv_accum_exact(&w.shape),
        "convolution accumulation size must be 1..={MAX_EXACT_ACCUM}"
    );
    require!(
        param_ok(node, 2, x.dtype, -1),
        "x_zero_point must match input dtype {} and be scalar",
        crate::registry::ort_dtype_name(x.dtype)
    );
    require!(
        param_ok(node, 3, w.dtype, w.shape[0]),
        "w_zero_point must match weight dtype {} and be scalar or per-output-channel",
        crate::registry::ort_dtype_name(w.dtype)
    );
    Ok(())
}

pub(super) fn qlinear_matmul_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 8 && node.num_outputs() == 1,
        "expects 8 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (a, b, o) = match (node.input_info(0), node.input_info(3), node.output_info(0)) {
        (Some(a), Some(b), Some(o)) => (a, b, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_int8or(a.dtype) || !is_int8or(b.dtype) || !is_int8or(o.dtype) {
        deny!("A, B, and output must each be int8 or uint8");
    }
    if a.shape.len() != 2 || b.shape.len() != 2 {
        deny!("A and B must be rank-2 matrices");
    }
    let (m, k, big_n) = (a.shape[0], a.shape[1], b.shape[1]);
    if k <= 0 || k != b.shape[0] || k > MAX_EXACT_ACCUM || m <= 0 || big_n <= 0 {
        deny!(
            "matrix dimensions must be positive, inner dimensions match, and K must be 1..={MAX_EXACT_ACCUM}"
        );
    }
    let f = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    require!(
        param_ok(node, 1, f, m),
        "a_scale must be float32 and scalar or length M"
    );
    require!(
        param_ok(node, 2, a.dtype, m),
        "a_zero_point must match A dtype and be scalar or length M"
    );
    require!(
        param_ok(node, 4, f, big_n),
        "b_scale must be float32 and scalar or length N"
    );
    require!(
        param_ok(node, 5, b.dtype, big_n),
        "b_zero_point must match B dtype and be scalar or length N"
    );
    require!(
        param_ok(node, 6, f, big_n),
        "y_scale must be float32 and scalar or length N"
    );
    require!(
        param_ok(node, 7, o.dtype, big_n),
        "y_zero_point must match output dtype and be scalar or length N"
    );
    Ok(())
}

pub(super) fn qlinear_conv_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        (8..=9).contains(&nin) && node.num_outputs() == 1,
        "expects 8 or 9 inputs and 1 output"
    );
    let (x, w, o) = match (node.input_info(0), node.input_info(3), node.output_info(0)) {
        (Some(x), Some(w), Some(o)) => (x, w, o),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    if !is_int8or(x.dtype) || !is_int8or(w.dtype) || !is_int8or(o.dtype) {
        deny!("input, weight, and output must each be int8 or uint8");
    }
    if (x.shape.len() != 3 && x.shape.len() != 4) || w.shape.len() != x.shape.len() {
        deny!("input/weight must have matching rank, with input rank 3 or 4");
    }
    if !static_positive(&x.shape) || !static_positive(&w.shape) {
        deny!("input and weight shapes must be static and positive");
    }
    let spatial_rank = x.shape.len() - 2;
    let big_m = w.shape[0];
    let group = node.int_attr("group", 1);
    require!(
        conv_attrs_ok(node, spatial_rank, &w.shape, x.shape[1], group),
        "convolution attributes, channels, group, or kernel shape are unsupported"
    );
    require!(
        conv_accum_exact(&w.shape),
        "convolution accumulation size must be 1..={MAX_EXACT_ACCUM}"
    );
    let f = ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    require!(param_ok(node, 1, f, -1), "x_scale must be a scalar float32");
    require!(
        param_ok(node, 2, x.dtype, -1),
        "x_zero_point must match input dtype and be scalar"
    );
    require!(
        param_ok(node, 4, f, big_m),
        "w_scale must be float32 and scalar or per-output-channel"
    );
    require!(
        param_ok(node, 5, w.dtype, big_m),
        "w_zero_point must match weight dtype and be scalar or per-output-channel"
    );
    require!(param_ok(node, 6, f, -1), "y_scale must be a scalar float32");
    require!(
        param_ok(node, 7, o.dtype, -1),
        "y_zero_point must match output dtype and be scalar"
    );
    if node.input_present(8) {
        match node.input_info(8) {
            Some(bi)
                if bi.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
                    && bi.shape.len() == 1
                    && bi.shape[0] == big_m => {}
            _ => deny!("bias must be int32 with one element per output channel"),
        }
    }
    Ok(())
}

// ---- QMoE ---------------------------------------------------------------------------------------
// Quantized Mixture-of-Experts (com.microsoft.QMoE). Supported subset: quant_type='int', symmetric
// int4/int8 column- or block-wise expert weights, top-k softmax routing, and SwiGLU (interleaved,
// swiglu_fusion=1) / silu / gelu / relu / identity activation. Compute is DENSE over experts: every
// expert is evaluated for every token and then masked by the top-k routing gate (weights that are
// zero outside a token's top-k). That avoids any data-dependent token scatter/gather, so the op is a
// handful of batched MLX matmuls that fuse into the compiled closure. Declined (left to ORT CPU):
// fc3 experts, asymmetric zero_points, router_weights, sparse-mixer, and fp4/fp8/wfp4afp8 quant.

pub(super) const QMOE_IN_INPUT: usize = 0;

pub(super) const QMOE_IN_ROUTER: usize = 1;

pub(super) const QMOE_IN_FC1_W: usize = 2;

pub(super) const QMOE_IN_FC1_S: usize = 3;

pub(super) const QMOE_IN_FC1_B: usize = 4;

pub(super) const QMOE_IN_FC2_W: usize = 5;

pub(super) const QMOE_IN_FC2_S: usize = 6;

pub(super) const QMOE_IN_FC2_B: usize = 7;

pub(super) const QMOE_IN_FC3_W: usize = 8;

pub(super) const QMOE_IN_FC1_ZP: usize = 11;

pub(super) const QMOE_IN_FC2_ZP: usize = 12;

pub(super) const QMOE_IN_ROUTER_W: usize = 14;
