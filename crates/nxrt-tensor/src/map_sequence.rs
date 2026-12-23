//! Typed Host storage for homogeneous sequences of scalar Float32 maps.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::sequence::{SequenceResult, resolve_index};
use crate::{Result, TensorError};
use nxrt_ir::DataType;

#[derive(Debug)]
pub enum MapKeys {
    Int64(Vec<i64>),
    String(Vec<String>),
}

impl MapKeys {
    pub fn dtype(&self) -> DataType {
        match self {
            Self::Int64(_) => DataType::Int64,
            Self::String(_) => DataType::String,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Int64(keys) => keys.len(),
            Self::String(keys) => keys.len(),
        }
    }
}

/// Shared homogeneous scalar values held by a map.
#[derive(Clone, Debug)]
pub enum MapValues {
    Float32(Arc<Vec<f32>>),
    Float64(Arc<Vec<f64>>),
    Int64(Arc<Vec<i64>>),
    String(Arc<Vec<String>>),
}

#[derive(Clone, Copy, Debug)]
pub enum MapValuesRef<'a> {
    Float32(&'a [f32]),
    Float64(&'a [f64]),
    Int64(&'a [i64]),
    String(&'a [String]),
}

impl MapValues {
    pub fn dtype(&self) -> DataType {
        match self {
            Self::Float32(_) => DataType::Float32,
            Self::Float64(_) => DataType::Float64,
            Self::Int64(_) => DataType::Int64,
            Self::String(_) => DataType::String,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Float32(values) => values.len(),
            Self::Float64(values) => values.len(),
            Self::Int64(values) => values.len(),
            Self::String(values) => values.len(),
        }
    }

    fn reorder(self, order: &[usize]) -> Result<Self> {
        let columns = self.len();
        if order.iter().copied().eq(0..columns) {
            return Ok(self);
        }
        Ok(match self {
            Self::Float32(values) => {
                Self::Float32(reorder_rows(&values, 1, columns, order)?.into())
            }
            Self::Float64(values) => {
                Self::Float64(reorder_rows(&values, 1, columns, order)?.into())
            }
            Self::Int64(values) => Self::Int64(reorder_rows(&values, 1, columns, order)?.into()),
            Self::String(values) => Self::String(reorder_rows(&values, 1, columns, order)?.into()),
        })
    }
}

/// One immutable map with typed scalar values and Int64 or String keys.
#[derive(Clone, Debug)]
pub struct MapValue {
    keys: Arc<MapKeys>,
    values: MapValues,
    offset: usize,
}

impl MapValue {
    /// Build a map from aligned keys and values. The last duplicate wins.
    pub fn from_entries(keys: MapKeys, values: MapValues) -> Result<Self> {
        if keys.len() != values.len() {
            return Err(TensorError::Internal(format!(
                "map has {} keys but {} values; supply one value per key",
                keys.len(),
                values.len()
            )));
        }
        let (keys, order) = canonical_keys(keys);
        Ok(Self {
            keys: keys.into(),
            values: values.reorder(&order)?,
            offset: 0,
        })
    }

    pub fn keys(&self) -> &MapKeys {
        &self.keys
    }

    pub fn value_dtype(&self) -> DataType {
        self.values.dtype()
    }

    pub fn values(&self) -> MapValuesRef<'_> {
        let range = self.offset..self.offset + self.keys.len();
        match &self.values {
            MapValues::Float32(values) => MapValuesRef::Float32(&values[range]),
            MapValues::Float64(values) => MapValuesRef::Float64(&values[range]),
            MapValues::Int64(values) => MapValuesRef::Int64(&values[range]),
            MapValues::String(values) => MapValuesRef::String(&values[range]),
        }
    }
}

/// Sequence of maps with a shared key set. This stores typed keys and scalar
/// values, not a byte tensor or a sequence of tensors.
#[derive(Clone, Debug)]
pub struct MapSequence {
    keys: Arc<MapKeys>,
    rows: usize,
    values: Arc<Vec<f32>>,
}

impl MapSequence {
    /// Convert one entry per input column to map rows. Key order is canonical;
    /// when a key occurs twice, the last column wins.
    pub fn from_columns(keys: MapKeys, rows: usize, values: Vec<f32>) -> Result<Self> {
        let columns = keys.len();
        if rows.checked_mul(columns) != Some(values.len()) {
            return Err(TensorError::Internal(format!(
                "map sequence with {rows} rows and {columns} columns needs one value per cell; got {} values",
                values.len()
            )));
        }
        let (keys, indices) = canonical_keys(keys);
        let values = if indices.iter().copied().eq(0..columns) {
            values
        } else {
            reorder_rows(&values, rows, columns, &indices)?
        };
        Ok(Self {
            keys: Arc::new(keys),
            rows,
            values: Arc::new(values),
        })
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// Keys shared by every map, in the same order as [`Self::values_at`].
    pub fn keys(&self) -> &MapKeys {
        &self.keys
    }

    /// The Float32 values of map `index`, in the sequence's shared key order.
    pub fn values_at(&self, index: usize) -> Option<&[f32]> {
        let columns = self.keys.len();
        (index < self.rows).then(|| &self.values[index * columns..(index + 1) * columns])
    }

    /// Share a row without copying keys or scores; negative indices count from the end.
    pub fn at(&self, index: i64) -> SequenceResult<MapValue> {
        let row = resolve_index("MapSequence::at", index, self.rows, false)?;
        Ok(MapValue {
            keys: Arc::clone(&self.keys),
            values: MapValues::Float32(Arc::clone(&self.values)),
            offset: row * self.keys.len(),
        })
    }
}

fn canonical_keys(keys: MapKeys) -> (MapKeys, Vec<usize>) {
    fn order<T: Ord>(keys: Vec<T>) -> (Vec<T>, Vec<usize>) {
        keys.into_iter()
            .enumerate()
            .map(|(index, key)| (key, index))
            .collect::<BTreeMap<_, _>>()
            .into_iter()
            .unzip()
    }
    match keys {
        MapKeys::Int64(keys) => {
            let (keys, order) = order(keys);
            (MapKeys::Int64(keys), order)
        }
        MapKeys::String(keys) => {
            let (keys, order) = order(keys);
            (MapKeys::String(keys), order)
        }
    }
}

fn reorder_rows<T: Clone>(
    values: &[T],
    rows: usize,
    columns: usize,
    order: &[usize],
) -> Result<Vec<T>> {
    let mut mapped = Vec::new();
    mapped.try_reserve_exact(rows * order.len()).map_err(|error| {
        TensorError::Internal(format!(
            "cannot allocate map values for {rows} rows and {} keys: {error}; reduce batch size",
            order.len()
        ))
    })?;
    for row in values.chunks_exact(columns) {
        mapped.extend(order.iter().map(|&index| row[index].clone()));
    }
    Ok(mapped)
}
