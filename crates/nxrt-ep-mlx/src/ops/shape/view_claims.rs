use super::*;

pub(super) fn concat_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() != 0 && node.num_outputs() == 1,
        "Concat expects 1+ inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let out = match node.output_info(0) {
        Some(o) if is_movable(o.dtype) => o.dtype,
        Some(o) => deny!(
            "output dtype {} is not a movable dtype supported on GPU",
            crate::registry::ort_dtype_name(o.dtype)
        ),
        None => deny!("missing output tensor type/shape info"),
    };
    for i in 0..node.num_inputs() {
        match node.input_info(i) {
            Some(info) if info.dtype == out => {}
            Some(info) => deny!(
                "input[{i}] dtype {} must match output dtype {}",
                crate::registry::ort_dtype_name(info.dtype),
                crate::registry::ort_dtype_name(out)
            ),
            None => deny!("input[{i}] has no tensor type/shape info"),
        }
    }
    Ok(())
}

pub(super) fn reshape_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 2 && node.num_outputs() == 1,
        "Reshape expects 2 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (data, out) = match movable_io(node) {
        Some(v) => v,
        None => deny!("missing tensor type/shape info on the data input or output"),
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
        node.input_info(1).map(|i| i.dtype) == Some(ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64),
        "Reshape `shape` input must be int64 (runtime shape-derived values resolve at trace time; data-dependent geometry uses eager translation and cyclic fusions are split)"
    );
    Ok(())
}

pub(super) fn movable_view_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "expects 1 input and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (data, out) = match movable_io(node) {
        Some(v) => v,
        None => deny!("missing tensor type/shape info on the input or output"),
    };
    require!(
        is_movable(data),
        "input dtype {} is not a movable numeric/Boolean dtype",
        crate::registry::ort_dtype_name(data)
    );
    require!(
        out == data,
        "output dtype {} must match input dtype {}",
        crate::registry::ort_dtype_name(out),
        crate::registry::ort_dtype_name(data)
    );
    Ok(())
}

pub(super) fn transpose_claim(node: &NodeView) -> ClaimResult {
    movable_view_claim(node)?;
    let info = match node.input_info(0) {
        Some(info) => info,
        None => deny!("Transpose requires tensor data"),
    };
    require!(
        info.shape.iter().all(|&dim| dim <= i64::from(i32::MAX)),
        "Transpose input dimensions must fit int32"
    );
    let (have_perm, perm) = node.ints_attr("perm");
    if node.input_rank_known(0) == Some(true) || have_perm {
        let rank = if node.input_rank_known(0) == Some(true) {
            info.shape.len()
        } else {
            perm.len()
        };
        let checked = checked_transpose_perm(rank, have_perm.then_some(perm.as_slice()));
        require!(checked.is_ok(), "{}", checked.unwrap_err());
    }
    Ok(())
}

pub(super) fn transpose_compile_shape_safety(
    node: &NodeView,
) -> crate::registry::CompileShapeSafety {
    if node.input_rank_known(0) == Some(true) {
        crate::registry::CompileShapeSafety::Shapeless
    } else {
        crate::registry::CompileShapeSafety::ShapeKeyedOnly {
            reason: "a runtime input rank determines the transpose permutation",
        }
    }
}

pub(super) fn rank_change_claim(node: &NodeView) -> ClaimResult {
    require!(
        (1..=2).contains(&node.num_inputs()) && node.num_outputs() == 1,
        "Unsqueeze/Squeeze expects 1 or 2 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (data, out) = match movable_io(node) {
        Some(v) => v,
        None => deny!("missing tensor type/shape info on the data input or output"),
    };
    require!(
        is_movable(data),
        "data dtype {} is not a movable numeric/Boolean dtype",
        crate::registry::ort_dtype_name(data)
    );
    require!(
        out == data,
        "output dtype {} must match data dtype {}",
        crate::registry::ort_dtype_name(out),
        crate::registry::ort_dtype_name(data)
    );
    let inserting = node.op_type() == "Unsqueeze";
    let (have_axes, axes) = {
        let have_axes = node
            .input_names()
            .get(1)
            .is_some_and(|name| !name.is_empty());
        if have_axes {
            let info = match node.input_info(1) {
                Some(info) => info,
                None => deny!("Squeeze/Unsqueeze axes must be an int64 tensor"),
            };
            require!(
                info.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                    && (node.input_rank_known(1) != Some(true) || info.shape.len() == 1),
                "Squeeze/Unsqueeze axes must be a one-dimensional int64 tensor"
            );
        }
        (have_axes, node.read_const_int64(1))
    };
    require!(!inserting || have_axes, "Unsqueeze requires axes");
    let info = match node.input_info(0) {
        Some(info) => info,
        None => deny!("Squeeze/Unsqueeze requires tensor data"),
    };
    require!(
        info.shape.iter().all(|&dim| dim <= i64::from(i32::MAX)),
        "Squeeze/Unsqueeze dimensions must fit int32"
    );

    if node.input_rank_known(0) == Some(true) && (!have_axes || axes.is_some()) {
        let checked = checked_rank_change_axes(&info.shape, axes.as_deref(), inserting);
        require!(checked.is_ok(), "{}", checked.unwrap_err());
    }
    Ok(())
}

pub(super) fn rank_change_compile_shape_safety(
    node: &NodeView,
) -> crate::registry::CompileShapeSafety {
    use crate::registry::CompileShapeSafety;
    if node.input_rank_known(0) == Some(true)
        && let Some(info) = node.input_info(0)
    {
        let (have_axes, axes) = {
            let have = node
                .input_names()
                .get(1)
                .is_some_and(|name| !name.is_empty());
            (have, node.read_const_int64(1))
        };
        if node.op_type() == "Unsqueeze" && axes.is_some() {
            return CompileShapeSafety::Shapeless;
        }
        if (!have_axes && info.shape.iter().all(|&dim| dim >= 0))
            || axes.as_deref().is_some_and(|axes| {
                checked_rank_change_axes(&info.shape, Some(axes), false)
                    .is_ok_and(|axes| axes.iter().all(|&axis| info.shape[axis as usize] == 1))
            })
        {
            return CompileShapeSafety::Shapeless;
        }
    }
    CompileShapeSafety::ShapeKeyedOnly {
        reason: "live axes and changing rank/singleton geometry require shape/value-keyed traces",
    }
}

pub(super) fn flatten_claim(node: &NodeView) -> ClaimResult {
    movable_view_claim(node)?;
    let info = match node.input_info(0) {
        Some(info) => info,
        None => deny!("Flatten requires tensor data"),
    };
    require!(
        info.shape.iter().all(|&dim| dim <= i64::from(i32::MAX)),
        "Flatten input dimensions must fit int32"
    );
    let axis = node.int_attr("axis", 1);
    require!(
        (-i64::from(i32::MAX)..=i64::from(i32::MAX)).contains(&axis),
        "Flatten axis exceeds the native int32 rank range"
    );
    if node.input_rank_known(0) == Some(true) {
        let axis = match checked_flatten_axis(info.shape.len(), axis) {
            Ok(axis) => axis,
            Err(error) => deny!("{error}"),
        };
        for dims in [&info.shape[..axis], &info.shape[axis..]] {
            if dims.iter().all(|&dim| dim >= 0) {
                let checked = checked_flatten_product(dims);
                require!(checked.is_ok(), "{}", checked.unwrap_err());
            }
        }
    }
    Ok(())
}

pub(super) fn flatten_compile_shape_safety(node: &NodeView) -> crate::registry::CompileShapeSafety {
    if node.input_rank_known(0) == Some(true)
        && node
            .input_info(0)
            .is_some_and(|info| info.shape.iter().all(|&dim| dim > 0))
    {
        crate::registry::CompileShapeSafety::Shapeless
    } else {
        crate::registry::CompileShapeSafety::ShapeKeyedOnly {
            reason: "concrete flattened products must not freeze across changing input geometry",
        }
    }
}

pub(super) fn expand_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 2 && node.num_outputs() == 1,
        "Expand expects 2 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (data, out) = match movable_io(node) {
        Some(v) => v,
        None => deny!("missing tensor type/shape info on the data input or output"),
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
        node.input_info(1).map(|i| i.dtype) == Some(ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64),
        "Expand `shape` input must be int64 (runtime shape-derived values resolve at trace time; a data-dependent shape falls back to eager)"
    );
    Ok(())
}

pub(super) fn slice_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        ({ (3..=5).contains(&nin) }) && node.num_outputs() == 1,
        "Slice expects 3-5 inputs and 1 output, got {}in/{}out",
        nin,
        node.num_outputs()
    );
    let (data, out) = match movable_io(node) {
        Some(v) => v,
        None => deny!("missing tensor type/shape info on the data input or output"),
    };
    let data_info = node.input_info(0).ok_or("Slice: missing input metadata")?;
    require!(
        node.input_rank_known(0) != Some(true) || !data_info.shape.is_empty(),
        "Slice: cannot slice a scalar"
    );
    require!(
        data_info.shape.iter().all(|&dim| dim <= i32::MAX as i64),
        "Slice: data dimensions must fit MLX int32 geometry"
    );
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
    let (starts, ends, axes, steps) = {
        require!(
            node.input_present(1) && node.input_present(2),
            "Slice: starts and ends are required"
        );
        let index_dtype = node.input_info(1).map(|info| info.dtype);
        for index in 1..nin {
            if !node.input_present(index) {
                continue;
            }
            let info = match node.input_info(index) {
                Some(info) if is_int_index(info.dtype) => info,
                _ => deny!("Slice: input {index} must be an int32/int64 tensor"),
            };
            require!(
                Some(info.dtype) == index_dtype,
                "Slice: control inputs must have the same dtype"
            );
            require!(
                node.input_rank_known(index) != Some(true) || info.shape.len() == 1,
                "Slice: input {index} must have rank one"
            );
        }
        let starts = node.read_const_ints_any(1);
        let ends = node.read_const_ints_any(2);
        let axes = if node.input_present(3) {
            node.read_const_ints_any(3)
        } else {
            starts
                .as_ref()
                .map(|starts| (0..starts.len() as i64).collect())
        };
        let steps = if node.input_present(4) {
            node.read_const_ints_any(4)
        } else {
            starts.as_ref().map(|starts| vec![1; starts.len()])
        };
        if let Some(steps) = &steps {
            require!(!steps.contains(&0), "Slice: steps must not be zero");
        }
        (starts, ends, axes, steps)
    };
    if node.input_rank_known(0) == Some(true)
        && let (Some(starts), Some(ends), Some(axes), Some(steps)) = (starts, ends, axes, steps)
    {
        checked_slice_axes(data_info.shape.len(), &starts, &ends, &axes, &steps)?;
    }
    Ok(())
}

pub(super) fn split_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    require!(
        nin != 0 && nin <= 2 && node.num_outputs() != 0,
        "Split expects 1-2 inputs and 1+ outputs, got {}in/{}out",
        nin,
        node.num_outputs()
    );
    let data = match node.input_info(0) {
        Some(d)
            if is_movable(d.dtype)
                && (node.input_rank_known(0) != Some(true) || !d.shape.is_empty()) =>
        {
            d
        }
        Some(d) => deny!(
            "Split: data dtype {} must be a movable GPU dtype and data must be non-scalar (shape {:?})",
            crate::registry::ort_dtype_name(d.dtype),
            d.shape
        ),
        None => deny!("missing data tensor type/shape info"),
    };
    require!(
        data.shape.iter().all(|&dim| dim <= i32::MAX as i64),
        "Split: data dimensions must fit MLX int32 geometry"
    );
    for i in 0..node.num_outputs() {
        match node.output_info(i) {
            Some(o) if o.dtype == data.dtype => {}
            Some(o) => deny!(
                "Split: output[{i}] dtype {} must match data dtype {}",
                crate::registry::ort_dtype_name(o.dtype),
                crate::registry::ort_dtype_name(data.dtype)
            ),
            None => deny!("Split: output[{i}] has no tensor type/shape info"),
        }
    }
    let axis = node.int_attr("axis", 0);
    let axis_size = if node.input_rank_known(0) == Some(true) {
        let rank = data.shape.len() as i64;
        require!(
            axis >= -rank && axis < rank,
            "axis {axis} is out of range for rank {rank}"
        );
        let extent = data.shape[norm_axis(axis, rank as i32) as usize];
        (extent >= 0).then_some(extent)
    } else {
        None
    };

    let (have_sizes, sizes) = if nin == 2 && node.input_present(1) {
        let info = node.input_info(1).ok_or("Split: missing split metadata")?;
        require!(
            info.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
            "Split: split sizes must be int64"
        );
        require!(
            node.input_rank_known(1) != Some(true) || info.shape.len() == 1,
            "Split: split sizes must have rank one"
        );
        (true, node.read_const_int64(1))
    } else {
        (false, None)
    };
    let num_outputs = node
        .has_attr("num_outputs")
        .then(|| node.int_attr("num_outputs", 0));
    if have_sizes && num_outputs.is_some() {
        deny!("Split: split sizes and num_outputs are mutually exclusive");
    }
    if !have_sizes || sizes.is_some() {
        checked_split_sizes(axis_size, node.num_outputs(), sizes.as_deref(), num_outputs)?;
    } else if let Some(info) = node.input_info(1)
        && info.shape.len() == 1
        && info.shape[0] >= 0
    {
        require!(
            info.shape[0] as usize == node.num_outputs(),
            "Split: `split` count {} must equal the number of outputs {}",
            info.shape[0],
            node.num_outputs()
        );
    }
    Ok(())
}

pub(super) fn split_to_sequence_claim(node: &NodeView) -> ClaimResult {
    require!(
        (1..=2).contains(&node.num_inputs()) && node.num_outputs() == 1,
        "SplitToSequence-24 expects 1-2 inputs and 1 output"
    );
    match node.input_kind(0) {
        Some(ValueKind::Tensor(info)) if is_movable(info.dtype) && !info.shape.is_empty() => {}
        Some(ValueKind::Tensor(info)) => deny!(
            "SplitToSequence-24: input must be a non-scalar movable tensor, got {} shape {:?}",
            crate::registry::ort_dtype_name(info.dtype),
            info.shape
        ),
        Some(kind) => deny!(
            "SplitToSequence-24: input must be a tensor, got {}",
            kind.description()
        ),
        None => deny!("SplitToSequence-24: input is absent"),
    }
    match node.output_kind(0) {
        Some(ValueKind::Sequence(inner)) if inner.tensor().is_some() => deny!(
            "SplitToSequence-24: sequence(tensor) output cannot cross the ORT 1.29 plugin EP boundary; KernelContext_GetOutput only allocates tensors"
        ),
        Some(kind) => deny!(
            "SplitToSequence-24: {} output is unsupported; only sequence(tensor) is valid and container outputs stay on CPU",
            kind.description()
        ),
        None => deny!("SplitToSequence-24: output type information is unavailable"),
    }
}
