use crate::{MobiusError, Result, builder::Parameter, component::TensorBinding};

pub(super) fn width_product(family: &str, role: &str, dimensions: &[usize]) -> Result<usize> {
    dimensions.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
        .filter(|&n| n > 0 && i64::try_from(n).is_ok())
        .ok_or_else(|| MobiusError::InvalidArgument(format!(
            "{family} {role} has invalid dimensions {dimensions:?}; supply positive geometry whose product fits int64"
        )))
}

pub(super) fn head_geometry(
    family: &str,
    q: usize,
    kv: usize,
    width: usize,
    rope: usize,
    base: f64,
    eps: f32,
) -> Result<(usize, usize)> {
    if q == 0
        || kv == 0
        || !q.is_multiple_of(kv)
        || rope == 0
        || rope > width
        || !rope.is_multiple_of(2)
        || !base.is_finite()
        || base <= 0.
        || !eps.is_finite()
        || eps < 0.
    {
        return Err(MobiusError::InvalidArgument(format!(
            "{family} invalid attention geometry: query heads {q}, KV heads {kv}, head width {width}, RoPE width/base {rope}/{base}, RMS epsilon {eps}; require grouped heads, positive even rotary width within the head, positive finite base and nonnegative finite epsilon"
        )));
    }
    Ok((
        width_product(family, "query width", &[q, width])?,
        width_product(family, "KV width", &[kv, width])?,
    ))
}

pub(super) fn weight_shape(family: &str, binding: &TensorBinding, shape: &[usize]) -> Result<()> {
    if binding.name.is_empty()
        || binding.logical_shape != shape
        || shape.iter().any(|&n| n == 0 || i64::try_from(n).is_err())
        || (binding.packed_format.is_none() && !binding.storage_dtype.is_float())
    {
        return Err(MobiusError::InvalidArgument(format!(
            "{family} weight {:?} has shape {:?} and dtype {:?}; bind its actual floating or packed weight with positive logical shape {shape:?}",
            binding.name, binding.logical_shape, binding.storage_dtype
        )));
    }
    Parameter::new(binding.clone()).validate_geometry()
}
