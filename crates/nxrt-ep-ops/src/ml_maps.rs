//! Portable ONNX-ML scalar conversions and map packing.

use nxrt_ep_api::{EpError, HostKernelData, HostKernelOutput, Result};
use nxrt_ir::ml_maps::{CastMap, MapCastTarget};

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("CastMap: {reason}"))
}

/// Pack an Int64-keyed Float32 map already sorted by the unique keys.
pub fn cast_float_map(spec: CastMap, keys: &[i64], values: &[f32]) -> Result<HostKernelOutput> {
    if keys.len() != values.len() || keys.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(invalid(
            "bind a canonical map with one value per unique Int64 key",
        ));
    }
    if let Some(width) = spec.sparse_width {
        for &key in keys {
            if usize::try_from(key).ok().is_none_or(|key| key >= width) {
                return Err(invalid(format_args!(
                    "SPARSE key {key} is outside 0..{width}; change the key, increase max_map, or use DENSE packing"
                )));
            }
        }
    }
    let data = match spec.target {
        MapCastTarget::Float32 => HostKernelData::Raw {
            dtype: spec.target.dtype(),
            bytes: pack(spec, keys, values, [0; 4], |_, value| Ok(value.to_le_bytes()))?
                .into_flattened(),
        },
        MapCastTarget::Int64 => HostKernelData::Raw {
            dtype: spec.target.dtype(),
            bytes: pack(spec, keys, values, [0; 8], |key, value| {
                const LIMIT: f32 = 9_223_372_036_854_775_808.0;
                if !(-LIMIT..LIMIT).contains(&value) {
                    return Err(invalid(format_args!(
                        "key {key} has Float32 value {value:?} outside the TO_INT64 range; supply a finite value within the range or select a different cast_to"
                    )));
                }
                Ok((value as i64).to_le_bytes())
            })?
            .into_flattened(),
        },
        MapCastTarget::String => HostKernelData::Strings(pack(
            spec, keys, values, "0.f".to_owned(), |_, value| {
                Ok(if value.is_nan() {
                    "nan".into()
                } else {
                    format!("{value:.6}")
                })
            },
        )?),
    };
    Ok(HostKernelOutput {
        shape: vec![1, spec.sparse_width.unwrap_or(keys.len())],
        data,
    })
}

fn pack<T: Clone>(
    spec: CastMap,
    keys: &[i64],
    values: &[f32],
    zero: T,
    cast: impl Fn(i64, f32) -> Result<T>,
) -> Result<Vec<T>> {
    let mut output = Vec::new();
    let width = spec.sparse_width.unwrap_or(keys.len());
    output.try_reserve_exact(width).map_err(|error| {
        invalid(format_args!(
            "cannot reserve an output of width {width}: {error}; reduce max_map or use DENSE packing"
        ))
    })?;
    if spec.sparse_width.is_some() {
        output.resize(width, zero);
        for (&key, &value) in keys.iter().zip(values) {
            output[key as usize] = cast(key, value)?;
        }
    } else {
        for (&key, &value) in keys.iter().zip(values) {
            output.push(cast(key, value)?);
        }
    }
    Ok(output)
}
