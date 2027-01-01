use super::*;

pub(crate) fn tile_payload_dtype(
    node: &NodeView,
) -> Result<ort::ONNXTensorElementDataType, std::borrow::Cow<'static, str>> {
    validate_tile_payload(movable_io(node))
}

pub(crate) fn validate_tile_payload(
    types: Option<(
        ort::ONNXTensorElementDataType,
        ort::ONNXTensorElementDataType,
    )>,
) -> Result<ort::ONNXTensorElementDataType, std::borrow::Cow<'static, str>> {
    let (data, out) = match types {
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
    Ok(data)
}

pub(super) fn tile_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 2 && node.num_outputs() == 1,
        "Tile expects 2 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    require!(node.num_attributes() == Some(0), "Tile has no attributes");
    let data = tile_payload_dtype(node)?;
    let repeats_info = node.input_info(1).ok_or("Tile: missing repeats metadata")?;
    require!(
        repeats_info.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        "Tile: repeats must be int64"
    );
    require!(
        node.input_rank_known(1) != Some(true) || repeats_info.shape.len() == 1,
        "Tile: repeats must have rank one"
    );
    let info = node.input_info(0).ok_or("Tile: missing data metadata")?;
    if !node.is_const_int64(1) {
        if node.input_rank_known(0) == Some(true) {
            if node.input_rank_known(1) == Some(true) && repeats_info.shape[0] >= 0 {
                checked_tile_repeats_metadata(&repeats_info.shape, info.shape.len())?;
            }
            if node.output_rank_known(0) == Some(true) {
                require!(
                    node.output_info(0)
                        .ok_or("Tile: missing output metadata")?
                        .shape
                        .len()
                        == info.shape.len(),
                    "Tile: output rank must match data rank"
                );
            }
        }
        if node.input_rank_known(1) == Some(true)
            && repeats_info.shape[0] >= 0
            && node.output_rank_known(0) == Some(true)
        {
            require!(
                node.output_info(0)
                    .ok_or("Tile: missing output metadata")?
                    .shape
                    .len() as i64
                    == repeats_info.shape[0],
                "Tile: output rank must match repeats length"
            );
        }
        return Ok(());
    }
    let repeats = node
        .read_const_int64(1)
        .ok_or("Tile: cannot read constant repeats")?;
    require!(
        node.input_rank_known(1) == Some(true),
        "Tile: repeats must have rank one"
    );
    let shape = if node.input_rank_known(0) == Some(true) {
        info.shape
    } else {
        vec![-1; repeats.len()]
    };
    let output = checked_tile_geometry(
        &shape,
        &repeats_info.shape,
        &repeats,
        mlx_dtype_from_onnx(data),
        true,
    )?;
    if node.output_rank_known(0) == Some(true) {
        let declared = node.output_info(0).ok_or("Tile: missing output metadata")?;
        require!(
            declared.shape.len() == output.len(),
            "Tile: output rank must match data rank"
        );
        require!(
            declared
                .shape
                .iter()
                .zip(&output)
                .all(|(&declared, &actual)| { declared < 0 || actual < 0 || declared == actual }),
            "Tile: declared output dimensions disagree with repeats"
        );
    }
    Ok(())
}

pub(super) fn tile_compile_shape_safety(node: &NodeView) -> crate::registry::CompileShapeSafety {
    if !node.is_const_int64(1) {
        return crate::registry::CompileShapeSafety::EagerOnly {
            reason: "Tile live repeats require fresh host values on every invocation",
        };
    }
    let shape = node
        .input_info(0)
        .filter(|_| node.input_rank_known(0) == Some(true))
        .map(|info| info.shape);
    tile_geometry_shape_safety(shape.as_deref(), node.read_const_int64(1).as_deref())
}

pub(super) fn tile_geometry_shape_safety(
    shape: Option<&[i64]>,
    repeats: Option<&[i64]>,
) -> crate::registry::CompileShapeSafety {
    use crate::registry::CompileShapeSafety;
    if shape.is_some_and(|shape| shape.iter().any(|&extent| extent > i64::from(i32::MAX))) {
        return CompileShapeSafety::EagerOnly {
            reason: "Tile metadata-only empty output must not pre-import wide input extents",
        };
    }
    if shape.is_some_and(|shape| shape.iter().all(|&extent| extent > 0))
        && repeats.is_some_and(|repeats| repeats.iter().all(|&repeat| repeat > 0))
    {
        CompileShapeSafety::Shapeless
    } else {
        CompileShapeSafety::ShapeKeyedOnly {
            reason: "conservatively shape-keyed: Tile emits concrete reshape/broadcast and empty output geometry",
        }
    }
}

pub(super) fn pad_claim(node: &NodeView) -> ClaimResult {
    let nin = node.num_inputs();
    let max_inputs = { 4 };
    require!(
        ({ (2..=max_inputs).contains(&nin) }) && node.num_outputs() == 1,
        "Pad: wrong input/output counts: {}in/{}out",
        nin,
        node.num_outputs()
    );
    let (data, out) = match movable_io(node) {
        Some(v) => v,
        None => deny!("missing tensor type/shape info on the data input or output"),
    };
    require!(
        is_movable(data),
        "data dtype {} is not a supported numeric or Boolean movement dtype",
        crate::registry::ort_dtype_name(data)
    );
    require!(
        out == data,
        "output dtype {} must match data dtype {}",
        crate::registry::ort_dtype_name(out),
        crate::registry::ort_dtype_name(data)
    );
    let mode = node.string_attr("mode", "constant");
    require!(
        matches!(mode.as_str(), "constant" | "reflect" | "edge" | "wrap"),
        "Pad: mode must be constant, reflect, edge, or wrap"
    );
    let data_info = node.input_info(0).ok_or("Pad: missing data metadata")?;
    let rank = if node.input_rank_known(0) == Some(true) {
        Some(data_info.shape.len())
    } else {
        None
    };
    require!(
        data_info
            .shape
            .iter()
            .all(|&extent| extent <= i64::from(i32::MAX)),
        "Pad: input dimensions must fit native int32 geometry"
    );
    let pads = {
        let info = node.input_info(1).ok_or("Pad: missing pads metadata")?;
        require!(
            info.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                && (node.input_rank_known(1) != Some(true) || info.shape.len() == 1),
            "Pad: pads must be a rank-one int64 tensor"
        );
        node.read_const_int64(1)
    };
    let known_count = |index: usize| {
        node.input_info(index).and_then(|info| {
            if node.input_rank_known(index) == Some(true) && info.shape.len() == 1 {
                usize::try_from(info.shape[0]).ok()
            } else {
                None
            }
        })
    };
    let pad_count = pads.as_ref().map(Vec::len).or_else(|| known_count(1));
    if let Some(count) = pad_count {
        require!(count % 2 == 0, "Pad: pads length must be even");
    }
    let axes = if node.input_present(3) {
        let info = node.input_info(3).ok_or("Pad: missing axes metadata")?;
        require!(
            is_int_index(info.dtype)
                && (node.input_rank_known(3) != Some(true) || info.shape.len() == 1),
            "Pad: axes must be a rank-one int32 or int64 tensor"
        );
        node.read_const_ints_any(3)
    } else {
        rank.map(|rank| (0..rank as i64).collect())
    };
    let axis_count = axes.as_ref().map(Vec::len).or_else(|| known_count(3));
    if let (Some(pad_count), Some(axis_count)) = (pad_count, axis_count) {
        require!(
            axis_count.checked_mul(2) == Some(pad_count),
            "Pad: pads length must be twice the axes length"
        );
    }
    if let (Some(rank), Some(axes)) = (rank, axes.as_ref()) {
        let count = pad_count.unwrap_or(
            axes.len()
                .checked_mul(2)
                .ok_or("Pad: axes count overflows")?,
        );
        checked_pad_axes(rank, axes, count)?;
        if let Some(pads) = pads.as_ref()
            && data_info.shape.iter().all(|&extent| extent >= 0)
        {
            checked_pad_geometry(&data_info.shape, axes, pads, &mode)?;
        }
    }
    if nin >= 3 && node.input_present(2) {
        match node.input_info(2) {
            Some(cv)
                if cv.dtype == data
                    && (node.input_rank_known(2) != Some(true) || cv.shape.is_empty()) => {}
            Some(cv) => deny!(
                "Pad: constant_value must be a scalar with dtype {} (got {} shape {:?})",
                crate::registry::ort_dtype_name(data),
                crate::registry::ort_dtype_name(cv.dtype),
                cv.shape
            ),
            None => deny!("Pad: constant_value input has no tensor type/shape info"),
        }
    }
    Ok(())
}

pub(super) fn identity_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "Identity expects 1 input and 1 output"
    );
    match (node.input_kind(0), node.output_kind(0)) {
        (Some(ValueKind::Tensor(_)), Some(ValueKind::Tensor(_))) => {}
        (Some(input), Some(output)) => deny!(
            "Identity: {} -> {} crosses the ORT 1.29 plugin EP boundary; sequence/optional outputs cannot be bound by KernelContext_GetOutput",
            input.description(),
            output.description()
        ),
        _ => deny!("Identity: missing input or output type information"),
    }
    movable_view_claim(node)
}

pub(super) fn range_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 3 && node.num_outputs() == 1,
        "Range expects 3 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let ty = match node.input_info(0) {
        Some(i) if is_range_type(i.dtype) => i.dtype,
        Some(i) => deny!(
            "Range: start dtype {} unsupported",
            crate::registry::ort_dtype_name(i.dtype)
        ),
        None => deny!("missing `start` tensor type/shape info"),
    };
    let out = match node.output_info(0) {
        Some(o) if o.dtype == ty && o.shape.len() == 1 => o,
        Some(o) => deny!(
            "Range: output dtype {} must equal start dtype {} and output must be 1-D (shape {:?})",
            crate::registry::ort_dtype_name(o.dtype),
            crate::registry::ort_dtype_name(ty),
            o.shape
        ),
        None => deny!("missing output tensor type/shape info"),
    };
    for i in 0..3 {
        let info = node.input_info(i).ok_or("Range: missing scalar metadata")?;
        require!(
            info.dtype == ty && node.input_rank_known(i) == Some(true) && info.shape.is_empty(),
            "Range: inputs must be scalars with the same dtype"
        );
    }
    if ty == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 {
        let mut bounds = [0i64; 3];
        for (i, value) in bounds.iter_mut().enumerate() {
            let values = match node.read_const_int64(i) {
                Some(values) if values.len() == 1 => values,
                _ => return Ok(()), // Live INT64 bounds are evaluated at an eager boundary.
            };
            *value = values[0];
        }
        let count = integer_range_count(bounds[0], bounds[1], bounds[2])?;
        require!(
            out.shape[0] == count as i64,
            "Range: inferred output extent {} disagrees with exact integer count {count}",
            out.shape[0]
        );
        return Ok(());
    }
    // Range's output extent is value-dependent, so the bounds MUST be constant scalar initializers:
    // claiming a runtime-bounded Range puts it in the compiled closure where its output feeds a
    // downstream shape/axes reader (e.g. ReduceMean axes in expanded RMSNormalization), forcing a
    // mid-compile-trace eval that aborts `mlx_compile`. Runtime bounds stay on CPU (vision-only value).
    let (start, limit, delta) = match (
        node.read_const_scalar_f64(0),
        node.read_const_scalar_f64(1),
        node.read_const_scalar_f64(2),
    ) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => deny!(
            "Range: `start`/`limit`/`delta` must be constant scalar initializers; this node's are runtime values — stays on CPU"
        ),
    };
    require!(delta != 0.0, "Range: `delta` must be non-zero");
    if ty == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16
        || ty == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16
    {
        let stash = node.int_attr("stash_type", 1);
        require!(
            stash == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT as i64
                || stash == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE as i64,
            "Range-27 fp16/bf16 stash_type must be FLOAT or DOUBLE"
        );
    }
    let count = ((limit - start) / delta).ceil().max(0.0);
    require!(
        count.is_finite() && count <= i32::MAX as f64,
        "Range: computed element count {count} is not finite or exceeds i32::MAX"
    );
    require!(
        out.shape[0] == count as i64,
        "Range: output extent {} must equal computed element count {}",
        out.shape[0],
        count as i64
    );
    Ok(())
}

pub(super) fn shape_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "Shape expects 1 input and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let data = match node.input_info(0) {
        Some(d) if d.dtype != 0 => d,
        Some(_) => deny!("Shape: data tensor dtype must be known"),
        None => deny!("missing data tensor type/shape info"),
    };
    let out = match node.output_info(0) {
        Some(o) if o.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 && o.shape.len() == 1 => o,
        Some(o) => deny!(
            "Shape: output must be a 1-D int64 tensor (got {} shape {:?})",
            crate::registry::ort_dtype_name(o.dtype),
            o.shape
        ),
        None => deny!("missing output tensor type/shape info"),
    };
    let rank = data.shape.len() as i64;
    let (s, e) = shape_interval(rank, node.int_attr("start", 0), node.int_attr("end", rank));
    require!(
        node.input_rank_known(0) != Some(true) || out.shape[0] < 0 || out.shape[0] == e - s,
        "Shape: output extent {} must equal the sliced rank interval {} (start..end)",
        out.shape[0],
        e - s
    );
    Ok(())
}

pub(super) fn size_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "Size expects 1 input and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    require!(
        matches!(node.input_info(0), Some(d) if d.dtype != 0),
        "Size: data must have known tensor type information"
    );
    require!(
        matches!(node.output_info(0), Some(o)
            if o.dtype == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
                && o.shape.is_empty()),
        "Size: output must be a scalar int64 tensor"
    );
    Ok(())
}

pub(super) fn metadata_compile_shape_safety(
    node: &NodeView,
) -> crate::registry::CompileShapeSafety {
    use crate::registry::CompileShapeSafety;
    match node.input_info(0) {
        Some(info)
            if !is_movable(info.dtype) || info.shape.iter().any(|&dim| dim > i32::MAX as i64) =>
        {
            CompileShapeSafety::EagerOnly {
                reason: "conservatively reads non-MLX tensor geometry without converting payloads",
            }
        }
        Some(info)
            if node.input_rank_known(0) == Some(true)
                && info.shape.iter().all(|&dim| dim >= 0)
                && node.input_is_host_readable(0) =>
        {
            CompileShapeSafety::Shapeless
        }
        Some(_) => CompileShapeSafety::ShapeKeyedOnly {
            reason: "runtime and intermediate tensor metadata must not freeze in shapeless traces",
        },
        None => CompileShapeSafety::EagerOnly {
            reason: "conservatively requires live tensor metadata",
        },
    }
}

pub(super) fn constant_of_shape_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 1 && node.num_outputs() == 1,
        "ConstantOfShape expects 1 input and 1 output, got {}in/{}out",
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
    // A constant `input` is checked here; a runtime one is resolved at trace time by `read_ints`,
    // exactly as Reshape's `shape` input is. Refusing the runtime form is what used to strand a
    // zero-init state tensor on CPU, and each such node is a partition boundary: on a dynamic-shape
    // Mamba model that split the graph into 79 fused subgraphs instead of 1.
    match node.read_const_int64(0) {
        Some(shape) => require!(
            shape.iter().all(|&d| d >= 0 && d <= i32::MAX as i64),
            "ConstantOfShape: shape dims must be in [0, i32::MAX] (got {:?})",
            shape
        ),
        None => require!(
            node.input_info(0).map(|i| i.dtype) == Some(ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64),
            "ConstantOfShape: `input` must be int64 (a runtime shape-derived value resolves at trace time)"
        ),
    }
    // ONNX defines `value` as a one-element tensor giving both the fill value and the output dtype;
    // omitting it means fp32 zero. Both forms are handled, so long as the output dtype is one MLX
    // can carry. `is_movable` rather than `is_mlx_supported`: this op only fills, never computes, so
    // it takes the same dtype set as the data-movement ops — float64 included, which GetCapability
    // then isolates onto an MLX CPU stream.
    require!(
        crate::registry::is_movable(out),
        "ConstantOfShape: output dtype {} is not an MLX dtype",
        crate::registry::ort_dtype_name(out)
    );
    // A `value` this cannot rebuild byte-exactly in an MLX dtype is left to CPU rather than
    // silently narrowed.
    if let Some(v) = node.attr_tensor_dtype("value") {
        require!(
            crate::registry::is_movable(v),
            "ConstantOfShape: `value` dtype {} is not an MLX dtype",
            crate::registry::ort_dtype_name(v)
        );
    }
    Ok(())
}

pub(super) fn constant_of_shape_compile_shape_safety(
    node: &NodeView,
) -> crate::registry::CompileShapeSafety {
    if node.is_constant_initializer(0) {
        crate::registry::CompileShapeSafety::Shapeless
    } else {
        crate::registry::CompileShapeSafety::ShapeKeyedOnly {
            reason: "runtime fill shape requires shape/value guards, not shapeless replay",
        }
    }
}

// The per-axis claim guards below index parallel arrays (input.shape/output.shape/sizes/scales) by
// axis and use the axis index in their decline messages — an iterator form would be less clear.
#[allow(clippy::needless_range_loop)]
pub(super) fn resize_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() >= 3 && node.num_inputs() <= 4 && node.num_outputs() == 1,
        "Resize expects 3-4 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (input, output) = match (node.input_info(0), node.output_info(0)) {
        (Some(input), Some(output)) => (input, output),
        _ => deny!("missing tensor type/shape info on the input or output"),
    };
    let rank = input.shape.len();
    // Spatial dims MAY be dynamic (<=0): the concrete input size is resolved at trace time from
    // `ctx.shape_of`, so we only require the resize TARGET to be statically determinable (constant
    // `scales`/`sizes`) and the batch/channel dims to be untouched. Rank must be known and match.
    require!(
        is_mlx_float(input.dtype),
        "Resize: input dtype {} must be an MLX float (fp32/fp16/bf16)",
        crate::registry::ort_dtype_name(input.dtype)
    );
    require!(
        output.dtype == input.dtype,
        "Resize: output dtype {} must match input dtype {}",
        crate::registry::ort_dtype_name(output.dtype),
        crate::registry::ort_dtype_name(input.dtype)
    );
    require!(
        rank != 0 && rank <= 4,
        "Resize: input rank {rank} unsupported (only 1-D..4-D tensors are claimed)"
    );
    require!(
        output.shape.len() == rank,
        "Resize: output rank {} must equal input rank {rank}",
        output.shape.len()
    );
    let mode = node.string_attr("mode", "nearest");
    require!(
        mode == "nearest" || mode == "linear",
        "Resize: only mode=nearest|linear are claimed (got mode={mode}; cubic stays on CPU)"
    );
    let coordinate_mode = node.string_attr("coordinate_transformation_mode", "half_pixel");
    require!(
        matches!(
            coordinate_mode.as_str(),
            "half_pixel" | "asymmetric" | "align_corners" | "pytorch_half_pixel"
        ),
        "Resize: coordinate_transformation_mode={coordinate_mode} is unsupported (only half_pixel|asymmetric|align_corners|pytorch_half_pixel are claimed)"
    );
    require!(
        mode != "nearest"
            || matches!(
                node.string_attr("nearest_mode", "round_prefer_floor")
                    .as_str(),
                "round_prefer_floor" | "round_prefer_ceil" | "floor" | "ceil"
            ),
        "Resize: nearest_mode={} is unsupported (only round_prefer_floor|round_prefer_ceil|floor|ceil are claimed)",
        node.string_attr("nearest_mode", "round_prefer_floor")
    );
    require!(
        node.int_attr("exclude_outside", 0) == 0,
        "Resize: exclude_outside=1 is unsupported — stays on CPU"
    );
    require!(
        node.int_attr("antialias", 0) == 0,
        "Resize: antialias=1 is unsupported — stays on CPU"
    );
    require!(
        !node.has_attr("axes"),
        "Resize: the `axes` attribute is unsupported (full-rank scales/sizes only) — stays on CPU"
    );
    require!(
        node.string_attr("keep_aspect_ratio_policy", "stretch") == "stretch",
        "Resize: only keep_aspect_ratio_policy=stretch is claimed — stays on CPU"
    );
    require!(
        !node.input_present(1),
        "Resize: the `roi` input (tf_crop_and_resize) is unsupported — stays on CPU"
    );
    let has_scales = node.input_present(2);
    let has_sizes = node.input_present(3);
    require!(
        has_scales != has_sizes,
        "Resize: exactly one of `scales` or `sizes` must be provided (not both/neither)"
    );
    // For rank>=3 the batch/channel axes (0,1) must NOT be resized — MLX resize here is
    // spatial-only, and a batch/channel target can't be verified against a dynamic input dim.
    let bc = if rank >= 3 { 2 } else { 0 };
    if has_sizes {
        // Constant `sizes` give the exact (static) output extents directly.
        let sizes = match node.read_const_int64(3) {
            Some(s) if s.len() == rank && s.iter().all(|&v| v >= 1) => s,
            Some(s) => deny!(
                "Resize: `sizes` must have rank {rank} with all entries >= 1 (got {:?})",
                s
            ),
            None => deny!(
                "Resize: only constant (initializer) `scales`/`sizes` are claimed; this node's are runtime/dynamic — precompute them or export a static-shape model"
            ),
        };
        for ax in 0..bc {
            // Batch/channel: input dim must be static and unchanged.
            require!(
                input.shape[ax] > 0 && sizes[ax] == input.shape[ax],
                "Resize: batch/channel dim {ax} must be static and unchanged (input {}, requested size {})",
                input.shape[ax],
                sizes[ax]
            );
        }
        for ax in bc..rank {
            // Where the output spatial dim is statically known, it must equal the requested size.
            require!(
                output.shape[ax] <= 0 || output.shape[ax] == sizes[ax],
                "Resize: static output spatial dim {ax} ({}) must equal requested size {}",
                output.shape[ax],
                sizes[ax]
            );
        }
        Ok(())
    } else {
        // Constant `scales`: the concrete output is `floor(scale * input)` computed at trace time.
        let scales = match node.read_const_f32(2) {
            Some(s) if s.len() == rank && s.iter().all(|&v| v > 0.0) => s,
            Some(s) => deny!(
                "Resize: `scales` must have rank {rank} with all entries > 0 (got {:?})",
                s
            ),
            None => deny!(
                "Resize: only constant (initializer) `scales`/`sizes` are claimed; this node's are runtime/dynamic — precompute them or export a static-shape model"
            ),
        };
        for ax in 0..bc {
            // Batch/channel scale must be exactly 1 (no resize).
            require!(
                (scales[ax] - 1.0).abs() <= f32::EPSILON,
                "Resize: batch/channel dim {ax} must not be resized (scale {} != 1)",
                scales[ax]
            );
        }
        for ax in bc..rank {
            // Where both input and output spatial dims are static, verify the computed extent.
            if input.shape[ax] > 0 && output.shape[ax] > 0 {
                let computed = (scales[ax] as f64 * input.shape[ax] as f64).floor() as i64;
                require!(
                    computed == output.shape[ax],
                    "Resize: spatial dim {ax} computed extent {computed} (floor(scale*input)) must equal static output {}",
                    output.shape[ax]
                );
            }
        }
        Ok(())
    }
}

pub(super) fn where_claim(node: &NodeView) -> ClaimResult {
    require!(
        node.num_inputs() == 3 && node.num_outputs() == 1,
        "Where expects 3 inputs and 1 output, got {}in/{}out",
        node.num_inputs(),
        node.num_outputs()
    );
    let (cond, x, y, out) = match (
        node.input_info(0),
        node.input_info(1),
        node.input_info(2),
        node.output_info(0),
    ) {
        (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
        _ => deny!("missing tensor type/shape info on an input or the output"),
    };
    let is_bool = |t| t == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    require!(
        is_bool(cond.dtype),
        "Where: `condition` must be bool (got {})",
        crate::registry::ort_dtype_name(cond.dtype)
    );
    require!(
        x.dtype == y.dtype && y.dtype == out.dtype,
        "Where: X/Y/output must share one dtype (got {}, {} -> {})",
        crate::registry::ort_dtype_name(x.dtype),
        crate::registry::ort_dtype_name(y.dtype),
        crate::registry::ort_dtype_name(out.dtype)
    );
    require!(
        is_mlx_numeric(x.dtype) || is_bool(x.dtype),
        "Where: X/Y dtype {} must be numeric or bool",
        crate::registry::ort_dtype_name(x.dtype)
    );
    require!(
        crate::registry::scalar_or_suffix_broadcast(&cond.shape, &out.shape)
            && crate::registry::scalar_or_suffix_broadcast(&x.shape, &out.shape)
            && crate::registry::scalar_or_suffix_broadcast(&y.shape, &out.shape),
        "Where: only scalar or trailing-suffix broadcast to the output shape is supported (cond {:?}, X {:?}, Y {:?} -> {:?})",
        cond.shape,
        x.shape,
        y.shape,
        out.shape
    );
    Ok(())
}
