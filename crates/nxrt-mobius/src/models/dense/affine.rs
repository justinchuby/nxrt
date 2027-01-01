use super::*;

pub(super) fn shape<'a>(
    tensors: &'a BTreeMap<String, TensorBinding>,
    key: &str,
) -> Result<&'a [usize]> {
    tensors
        .get(key)
        .map(|t| t.logical_shape.as_slice())
        .ok_or_else(|| invalid(key, "required semantic tensor role has no source binding"))
}

pub(crate) fn source_parameter(
    tensors: &BTreeMap<String, TensorBinding>,
    name: &str,
) -> Result<Parameter> {
    tensors
        .get(name)
        .cloned()
        .map(Parameter::new)
        .ok_or_else(|| {
            invalid(
                name,
                "required semantic parameter has no original source binding",
            )
        })
}

pub(crate) fn source_affine(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &LinearWeights,
    used: &mut BTreeSet<String>,
) -> Result<Linear> {
    bind_affine(tensors, role, WeightOrientation::OutputInput, used)
}

pub(super) fn bind_affine(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &LinearWeights,
    orientation: WeightOrientation,
    used: &mut BTreeSet<String>,
) -> Result<Linear> {
    let linear = build_affine(tensors, role, orientation)?;
    used.insert(role.weight.clone());
    used.extend(role.bias.iter().chain(&role.scale).cloned());
    Ok(linear)
}

pub(super) fn build_affine(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &LinearWeights,
    orientation: WeightOrientation,
) -> Result<Linear> {
    let mut linear = Linear::with_orientation(
        source_parameter(tensors, &role.weight)?,
        role.bias
            .as_ref()
            .map(|name| source_parameter(tensors, name))
            .transpose()?,
        DataType::Float32,
        orientation,
    )?;
    if let Some(scale) = &role.scale {
        linear = linear.with_output_scale(output_scale_parameter(tensors, role, scale)?)?;
    }
    Ok(linear)
}

pub(super) fn output_scale_parameter(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &LinearWeights,
    scale: &str,
) -> Result<Parameter> {
    let parameter = source_parameter(tensors, scale)?;
    let binding = parameter.binding();
    require(
        scale,
        binding.storage_dtype == DataType::Float32 && binding.packed_format.is_none(),
        &format!(
            "output scale for projection {:?} is stored as {:?} (packed format {:?}); expected one unpacked Float32 value",
            role.weight, binding.storage_dtype, binding.packed_format
        ),
    )?;
    Ok(parameter)
}

pub(super) fn validate_norm_bias(
    tensors: &BTreeMap<String, TensorBinding>,
    kind: NormalizationKind,
    bias: Option<&str>,
    hidden: usize,
    used: &mut BTreeSet<String>,
) -> Result<()> {
    if let Some(name) = bias {
        require(
            name,
            kind == NormalizationKind::Layer,
            "RMS normalization cannot consume an additive normalization bias",
        )?;
        require(
            name,
            shape(tensors, name)? == [hidden],
            "normalization bias must have one value per hidden feature",
        )?;
        used.insert(name.into());
    }
    Ok(())
}

pub fn source_projection(
    tensors: &BTreeMap<String, TensorBinding>,
    weights: &QkvWeights,
    used: &mut BTreeSet<String>,
) -> Result<Projection3> {
    source_projection_with(tensors, weights, used, |w, used| {
        source_affine(tensors, w, used)
    })
}

pub(super) fn source_projection_with(
    tensors: &BTreeMap<String, TensorBinding>,
    weights: &QkvWeights,
    used: &mut BTreeSet<String>,
    mut affine: impl FnMut(&LinearWeights, &mut BTreeSet<String>) -> Result<Linear>,
) -> Result<Projection3> {
    match weights {
        QkvWeights::Separate { query, key, value } => Projection3::separate(
            affine(query, used)?,
            affine(key, used)?,
            affine(value, used)?,
        ),
        QkvWeights::Fused {
            projection,
            widths,
            output_biases,
        } => {
            let projection = affine(projection, used)?;
            let biases = match output_biases {
                None => None,
                Some([query, key, value]) => {
                    let actual = [
                        source_parameter(tensors, query)?,
                        source_parameter(tensors, key)?,
                        source_parameter(tensors, value)?,
                    ];
                    used.extend([query.clone(), key.clone(), value.clone()]);
                    Some(actual)
                }
            };
            Projection3::fused(projection, *widths, biases)
        }
        QkvWeights::Grouped {
            projection,
            groups,
            widths,
            output_biases,
        } => {
            let projection = affine(projection, used)?;
            let [query, key, value] = output_biases.each_ref().map(|name| {
                name.as_ref()
                    .map(|name| -> Result<_> {
                        let bias = source_parameter(tensors, name)?;
                        used.insert(name.clone());
                        Ok(bias)
                    })
                    .transpose()
            });
            Projection3::grouped(projection, *groups, *widths, [query?, key?, value?])
        }
    }
}
