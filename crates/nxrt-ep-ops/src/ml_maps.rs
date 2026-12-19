//! Portable ONNX-ML scalar conversions and map packing.

use nxrt_ep_api::{EpError, HostKernelData, HostKernelOutput, Result};
use nxrt_ir::ml_maps::{CastMap, MapCastTarget};

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("CastMap: {reason}"))
}

#[derive(Clone, Copy)]
pub enum CastMapInput<'a> {
    Float32(&'a [f32]),
    String(&'a [String]),
}

impl<'a> CastMapInput<'a> {
    fn len(self) -> usize {
        match self {
            Self::Float32(values) => values.len(),
            Self::String(values) => values.len(),
        }
    }

    fn at(self, index: usize) -> Scalar<'a> {
        match self {
            Self::Float32(values) => Scalar::Float32(values[index]),
            Self::String(values) => Scalar::String(&values[index]),
        }
    }
}

enum Scalar<'a> {
    Float32(f32),
    String(&'a str),
}

impl Scalar<'_> {
    fn into_f32(self, key: i64) -> Result<f32> {
        match self {
            Self::Float32(value) => Ok(value),
            Self::String(value) => {
                let invalid_float = || {
                    invalid(format_args!(
                        "key {key} has a String value that is not a representable TO_FLOAT number; supply a valid Float32 literal"
                    ))
                };
                let text = value.trim();
                let value = text.parse::<f32>().map_err(|_| invalid_float())?;
                let magnitude = text.trim_start_matches(['+', '-']);
                if value.is_infinite()
                    && !(magnitude.eq_ignore_ascii_case("inf")
                        || magnitude.eq_ignore_ascii_case("infinity"))
                {
                    return Err(invalid_float());
                }
                Ok(value)
            }
        }
    }

    fn into_i64(self, key: i64) -> Result<i64> {
        match self {
            Self::String(value) => value.trim().parse::<i64>().map_err(|_| invalid(format_args!(
                "key {key} has a String value that is not a representable TO_INT64 number; supply a valid decimal Int64 literal"
            ))),
            Self::Float32(value) => {
                const LIMIT: f32 = 9_223_372_036_854_775_808.0;
                if !(-LIMIT..LIMIT).contains(&value) {
                    return Err(invalid(format_args!(
                        "key {key} has Float32 value {value:?} outside the TO_INT64 range; supply a finite value within the range or select a different cast_to"
                    )));
                }
                Ok(value as i64)
            }
        }
    }

    fn into_text(self) -> String {
        match self {
            Self::Float32(value) if value.is_nan() => "nan".into(),
            Self::Float32(value) => format!("{value:.6}"),
            Self::String(value) => value.to_owned(),
        }
    }
}

/// Pack an Int64-keyed map already sorted by the unique keys.
pub fn cast_map(spec: CastMap, keys: &[i64], values: CastMapInput<'_>) -> Result<HostKernelOutput> {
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
            bytes: pack(spec, keys, values, [0; 4], |key, value| {
                Ok(value.into_f32(key)?.to_le_bytes())
            })?
            .into_flattened(),
        },
        MapCastTarget::Int64 => HostKernelData::Raw {
            dtype: spec.target.dtype(),
            bytes: pack(spec, keys, values, [0; 8], |key, value| {
                Ok(value.into_i64(key)?.to_le_bytes())
            })?
            .into_flattened(),
        },
        MapCastTarget::String => {
            HostKernelData::Strings(pack(spec, keys, values, "0.f".to_owned(), |_, value| {
                Ok(value.into_text())
            })?)
        }
    };
    Ok(HostKernelOutput {
        shape: vec![1, spec.sparse_width.unwrap_or(keys.len())],
        data,
    })
}

fn pack<T: Clone>(
    spec: CastMap,
    keys: &[i64],
    values: CastMapInput<'_>,
    zero: T,
    cast: impl Fn(i64, Scalar<'_>) -> Result<T>,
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
        for (index, &key) in keys.iter().enumerate() {
            output[key as usize] = cast(key, values.at(index))?;
        }
    } else {
        for (index, &key) in keys.iter().enumerate() {
            output.push(cast(key, values.at(index))?);
        }
    }
    Ok(output)
}

/// Project typed map values to vocabulary columns. A missing value at a
/// vocabulary column gets its type's zero; every map entry must be used.
pub fn project_vocabulary<T: Clone + Default>(
    values: &[T],
    slots: &[Option<usize>],
) -> Result<Vec<T>> {
    let fail = |detail: String| EpError::KernelFailed(format!("DictVectorizer: {detail}"));
    let mut output = Vec::new();
    output.try_reserve_exact(slots.len()).map_err(|error| {
        fail(format!(
            "cannot reserve {} vocabulary columns: {error}; reduce the vocabulary width",
            slots.len()
        ))
    })?;
    let mut seen = vec![false; values.len()];
    for (column, entry) in slots.iter().copied().enumerate() {
        let value = if let Some(entry) = entry {
            let value = values.get(entry).ok_or_else(|| {
                fail(format!("vocabulary column {column} references missing map entry {entry}; provide a vocabulary matching the map"))
            })?;
            seen[entry] = true;
            value.clone()
        } else {
            T::default()
        };
        output.push(value);
    }
    if let Some(index) = seen.iter().position(|&found| !found) {
        return Err(fail(format!(
            "input map entry {index} in sorted key order is absent from the vocabulary; include every input map key in the vocabulary"
        )));
    }
    Ok(output)
}
