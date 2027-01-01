use super::*;

pub(super) fn gather_like_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 2 && node.num_outputs() == 1,
        "Gather/GatherElements expects 2 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (data, out) = match movable_io(node) {
        Some(v) => v,
        None => deny!("missing tensor type/shape info on the data input or output"),
    };
    let idx = match node.input_info(1) {
        Some(i) => i.dtype,
        None => deny!("missing tensor type/shape info on the indices input"),
    };
    require!(
        is_movable(data),
        "data dtype {} is not a movable dtype supported on GPU",
        crate::registry::ort_dtype_name(data)
    );
    require!(
        out == data,
        "output dtype {} must match data dtype {}",
        crate::registry::ort_dtype_name(out),
        crate::registry::ort_dtype_name(data)
    );
    require!(
        is_int_index(idx),
        "indices dtype {} must be int32/int64",
        crate::registry::ort_dtype_name(idx)
    );
    Ok(())
}

pub(super) fn scatter_elements_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 3 && node.num_outputs() == 1,
        "ScatterElements expects 3 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let reduction = node.string_attr("reduction", "none");
    require!(
        reduction == "none" || reduction == "add" || reduction == "mean",
        "ScatterElements supports none, add at opset16+, and mean at opset29+; use a supported reduction or another execution provider"
    );
    let (data, indices, updates, out) = match (
        node.input_info(0),
        node.input_info(1),
        node.input_info(2),
        node.output_info(0),
    ) {
        (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    require!(
        is_mlx_float(data.dtype)
            || reduction == "add" && data.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
            || reduction == "mean"
                && (is_mlx_numeric(data.dtype) || crate::registry::is_float64(data.dtype)),
        "ScatterElements data dtype {} unsupported: replacement supports fp32/fp16/bf16; add also supports exact INT64 within its update-axis limit; mean supports real numeric types",
        crate::registry::ort_dtype_name(data.dtype)
    );
    require!(
        is_int_index(indices.dtype),
        "indices dtype {} must be int32/int64",
        crate::registry::ort_dtype_name(indices.dtype)
    );
    require!(
        updates.dtype == data.dtype && out.dtype == data.dtype,
        "updates/output dtype must match data dtype {} (got updates {}, out {})",
        crate::registry::ort_dtype_name(data.dtype),
        crate::registry::ort_dtype_name(updates.dtype),
        crate::registry::ort_dtype_name(out.dtype)
    );
    require!(
        !data.shape.is_empty(),
        "data must have rank >= 1 (scalar data is unsupported)"
    );
    require!(
        compatible_shape(&indices.shape, &updates.shape),
        "indices shape {:?} must equal updates shape {:?}",
        indices.shape,
        updates.shape
    );
    require!(
        indices.shape.len() == data.shape.len(),
        "indices rank {} must equal data rank {}",
        indices.shape.len(),
        data.shape.len()
    );
    require!(
        compatible_shape(&out.shape, &data.shape),
        "output shape {:?} must equal data shape {:?}",
        out.shape,
        data.shape
    );
    let rank = data.shape.len() as i64;
    let axis = node.int_attr("axis", 0);
    require!(
        axis >= -rank && axis < rank,
        "axis {axis} is out of range for rank {rank}"
    );
    let ax = norm_axis(axis, rank as i32) as usize;
    if reduction == "add"
        && data.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
        && let Err(reason) = check_i64_scatter_axis_updates(indices.shape[ax])
    {
        deny!("{reason}");
    }
    for i in 0..data.shape.len() {
        require!(
            i == ax
                || indices.shape[i] < 0
                || data.shape[i] < 0
                || indices.shape[i] <= data.shape[i],
            "on non-axis dim {i}, indices extent {} must be <= data extent {}",
            indices.shape[i],
            data.shape[i]
        );
    }
    Ok(())
}

pub(super) fn center_crop_pad_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 2 && node.num_outputs() == 1,
        "CenterCropPad expects 2 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (data, output) = match (node.input_info(0), node.output_info(0)) {
        (Some(data), Some(output)) => (data, output),
        _ => deny!("CenterCropPad: missing tensor type/shape info"),
    };
    require!(
        is_movable(data.dtype) && output.dtype == data.dtype,
        "CenterCropPad: input/output must share a movable dtype"
    );
    require!(
        !data.shape.is_empty()
            && data.shape.iter().all(|&d| d >= 0)
            && output.shape.iter().all(|&d| d >= 0),
        "CenterCropPad: input/output shapes must be fully static"
    );
    let target = match node.read_const_int64(1) {
        Some(target) => target,
        None => deny!("CenterCropPad: `shape` must be a constant int64 initializer"),
    };
    let rank = data.shape.len() as i64;
    let (have_axes, axes) = node.ints_attr("axes");
    let axes = if have_axes { axes } else { (0..rank).collect() };
    require!(
        target.len() == axes.len(),
        "CenterCropPad: shape length {} must equal axes length {}",
        target.len(),
        axes.len()
    );
    require!(
        output.shape.len() == data.shape.len(),
        "CenterCropPad: output rank must equal input rank"
    );
    let mut expected = data.shape.clone();
    let mut seen = vec![false; rank as usize];
    for (&axis, &size) in axes.iter().zip(&target) {
        require!(
            axis >= -rank && axis < rank,
            "CenterCropPad: axis {axis} is out of range for rank {rank}"
        );
        require!(
            size >= 0 && size <= i32::MAX as i64,
            "CenterCropPad: target sizes must be in [0, i32::MAX]"
        );
        let axis = norm_axis(axis, rank as i32) as usize;
        require!(!seen[axis], "CenterCropPad: axes must be unique");
        seen[axis] = true;
        expected[axis] = size;
    }
    require!(
        output.shape == expected,
        "CenterCropPad: output shape {:?} must equal expected {:?}",
        output.shape,
        expected
    );
    Ok(())
}

pub(super) fn compress_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 2 && node.num_outputs() == 1,
        "Compress expects 2 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (data, condition, output) =
        match (node.input_info(0), node.input_info(1), node.output_info(0)) {
            (Some(data), Some(condition), Some(output)) => (data, condition, output),
            _ => deny!("Compress: missing tensor type/shape info"),
        };
    require!(
        is_movable(data.dtype) && output.dtype == data.dtype,
        "Compress: input/output must share a movable dtype"
    );
    require!(
        condition.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL && condition.shape.len() == 1,
        "Compress: condition must be a rank-1 bool tensor"
    );
    require!(
        node.is_constant_initializer(1),
        "Compress: condition must be a constant initializer because the output extent is value-dependent"
    );
    require!(
        data.shape.iter().all(|&d| d >= 0) && output.shape.iter().all(|&d| d >= 0),
        "Compress: input/output shapes must be fully static"
    );
    if node.has_attr("axis") {
        let rank = data.shape.len() as i64;
        let axis = node.int_attr("axis", 0);
        require!(
            rank > 0 && axis >= -rank && axis < rank,
            "Compress: axis {axis} is out of range for rank {rank}"
        );
        require!(
            output.shape.len() == data.shape.len(),
            "Compress: output rank must equal input rank when axis is present"
        );
        let ax = norm_axis(axis, rank as i32) as usize;
        require!(
            output
                .shape
                .iter()
                .enumerate()
                .all(|(i, &d)| i == ax || d == data.shape[i]),
            "Compress: non-axis output dimensions must equal the input dimensions"
        );
    } else {
        require!(
            output.shape.len() == 1,
            "Compress without axis must produce a rank-1 output"
        );
    }
    Ok(())
}

pub(super) fn depth_to_space_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "DepthToSpace expects 1 input and 1 output"
    );
    let (data, output) = match (node.input_info(0), node.output_info(0)) {
        (Some(data), Some(output)) => (data, output),
        _ => deny!("DepthToSpace: missing tensor type/shape info"),
    };
    require!(
        is_movable(data.dtype) && output.dtype == data.dtype,
        "DepthToSpace: input/output must share a movable dtype"
    );
    require!(
        data.shape.len() == 4 && data.shape.iter().all(|&d| d >= 0),
        "DepthToSpace: only fully-static rank-4 NCHW input is supported"
    );
    let block = node.int_attr("blocksize", 0);
    require!(
        block > 0 && block <= i32::MAX as i64,
        "DepthToSpace: blocksize must be positive"
    );
    require!(
        data.shape[1] % (block * block) == 0,
        "DepthToSpace: channel extent must be divisible by blocksize squared"
    );
    let mode = node.string_attr("mode", "DCR");
    require!(
        mode == "DCR" || mode == "CRD",
        "DepthToSpace: mode must be DCR or CRD"
    );
    let expected = vec![
        data.shape[0],
        data.shape[1] / (block * block),
        data.shape[2] * block,
        data.shape[3] * block,
    ];
    require!(
        output.shape == expected,
        "DepthToSpace: output shape {:?} must equal expected {:?}",
        output.shape,
        expected
    );
    Ok(())
}

pub(super) fn eye_like_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "EyeLike expects 1 input and 1 output"
    );
    let (input, output) = match (node.input_info(0), node.output_info(0)) {
        (Some(input), Some(output)) => (input, output),
        _ => deny!("EyeLike: missing tensor type/shape info"),
    };
    require!(
        input.shape.len() == 2 && input.shape.iter().all(|&d| d >= 0),
        "EyeLike: input must be a fully-static rank-2 tensor"
    );
    require!(
        is_mlx_numeric(input.dtype) && is_mlx_numeric(output.dtype),
        "EyeLike: input/output dtypes must be MLX-compatible numeric types"
    );
    require!(
        output.shape == input.shape,
        "EyeLike: output shape must equal input shape"
    );
    let expected_dtype = node.int_attr("dtype", input.dtype as i64);
    require!(
        expected_dtype == output.dtype as i64,
        "EyeLike: output dtype must match the dtype attribute or input dtype"
    );
    let k = node.int_attr("k", 0);
    require!(
        k >= i32::MIN as i64 && k <= i32::MAX as i64,
        "EyeLike: k must fit int32"
    );
    Ok(())
}

pub(super) fn reverse_sequence_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 2 && node.num_outputs() == 1,
        "ReverseSequence expects 2 inputs and 1 output"
    );
    let (data, lengths, output) =
        match (node.input_info(0), node.input_info(1), node.output_info(0)) {
            (Some(data), Some(lengths), Some(output)) => (data, lengths, output),
            _ => deny!("ReverseSequence: missing tensor type/shape info"),
        };
    require!(
        is_movable(data.dtype) && output.dtype == data.dtype && output.shape == data.shape,
        "ReverseSequence: input/output must have the same movable dtype and shape"
    );
    require!(
        data.shape.len() >= 2 && data.shape.iter().all(|&d| d >= 0),
        "ReverseSequence: input must have rank >= 2 and a fully-static shape"
    );
    require!(
        lengths.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 && lengths.shape.len() == 1,
        "ReverseSequence: sequence_lens must be rank-1 int64"
    );
    let rank = data.shape.len() as i64;
    let batch_axis = node.int_attr("batch_axis", 1);
    let time_axis = node.int_attr("time_axis", 0);
    require!(
        batch_axis >= -rank && batch_axis < rank && time_axis >= -rank && time_axis < rank,
        "ReverseSequence: batch_axis/time_axis must be in range"
    );
    let batch_axis = norm_axis(batch_axis, rank as i32) as usize;
    let time_axis = norm_axis(time_axis, rank as i32) as usize;
    require!(
        batch_axis != time_axis,
        "ReverseSequence: batch_axis and time_axis must differ"
    );
    require!(
        lengths.shape[0] == data.shape[batch_axis],
        "ReverseSequence: sequence_lens length must equal the batch extent"
    );
    Ok(())
}

pub(super) fn scatter_nd_compile_policy(reduction: &str) -> crate::registry::CompileShapeSafety {
    if reduction == "add" || reduction == "mean" {
        crate::registry::CompileShapeSafety::EagerOnly {
            reason: "validates live scatter reduction indices before unchecked MLX scatter writes",
        }
    } else {
        crate::registry::CompileShapeSafety::ShapeKeyedOnly {
            reason: crate::registry::MLX_SCATTER_SHAPE_REASON,
        }
    }
}

pub(super) fn scatter_nd_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 3 && node.num_outputs() == 1,
        "ScatterND expects 3 inputs and 1 output"
    );
    let reduction = node.string_attr("reduction", "none");
    require!(
        reduction == "none" || reduction == "add" || reduction == "mean",
        "ScatterND supports none/add and opset-29 mean; use a supported reduction or another execution provider"
    );
    let (data, indices, updates, output) = match (
        node.input_info(0),
        node.input_info(1),
        node.input_info(2),
        node.output_info(0),
    ) {
        (Some(data), Some(indices), Some(updates), Some(output)) => {
            (data, indices, updates, output)
        }
        _ => deny!("ScatterND: missing tensor type/shape info"),
    };
    require!(
        is_mlx_float(data.dtype)
            || reduction == "mean"
                && (is_mlx_numeric(data.dtype) || crate::registry::is_float64(data.dtype)),
        "ScatterND data must be fp32/fp16/bf16 for none/add, or a real numeric type for mean"
    );
    let compatible = |left: &[i64], right: &[i64]| {
        left.len() == right.len()
            && left
                .iter()
                .zip(right)
                .all(|(&a, &b)| a >= -1 && b >= -1 && (a < 0 || b < 0 || a == b))
    };
    require!(
        updates.dtype == data.dtype
            && output.dtype == data.dtype
            && compatible(&data.shape, &output.shape),
        "ScatterND: data/output dtype or shape mismatch"
    );
    require!(
        is_int_index(indices.dtype) && !indices.shape.is_empty() && !data.shape.is_empty(),
        "ScatterND: requires integer index tuples and positive ranks"
    );
    let width = *indices.shape.last().unwrap();
    require!(
        (width >= 0) && width as usize <= data.shape.len(),
        "ScatterND: index tuple width must be static and within data rank"
    );
    let mut expected = indices.shape[..indices.shape.len() - 1].to_vec();
    expected.extend_from_slice(&data.shape[width as usize..]);
    require!(
        compatible(&expected, &updates.shape),
        "ScatterND: incompatible updates shape"
    );
    Ok(())
}

pub(super) fn space_to_depth_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "SpaceToDepth expects 1 input and 1 output"
    );
    let (data, output) = match (node.input_info(0), node.output_info(0)) {
        (Some(data), Some(output)) => (data, output),
        _ => deny!("SpaceToDepth: missing tensor type/shape info"),
    };
    require!(
        is_movable(data.dtype) && output.dtype == data.dtype,
        "SpaceToDepth: input/output must share a movable dtype"
    );
    require!(
        data.shape.len() == 4 && data.shape.iter().all(|&d| d >= 0),
        "SpaceToDepth: only fully-static rank-4 NCHW input is supported"
    );
    let block = node.int_attr("blocksize", 0);
    require!(
        block > 0 && block <= i32::MAX as i64,
        "SpaceToDepth: blocksize must be positive"
    );
    require!(
        data.shape[2] % block == 0 && data.shape[3] % block == 0,
        "SpaceToDepth: spatial extents must be divisible by blocksize"
    );
    let mode = node.string_attr("mode", "DCR");
    require!(
        mode == "DCR" || mode == "CRD",
        "SpaceToDepth: mode must be DCR or CRD"
    );
    let expected = vec![
        data.shape[0],
        data.shape[1] * block * block,
        data.shape[2] / block,
        data.shape[3] / block,
    ];
    require!(
        output.shape == expected,
        "SpaceToDepth: output shape {:?} must equal expected {:?}",
        output.shape,
        expected
    );
    Ok(())
}
