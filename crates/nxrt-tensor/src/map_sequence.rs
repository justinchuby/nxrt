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

/// One immutable map with scalar Float32 values and Int64 or String keys.
#[derive(Clone, Debug)]
pub struct FloatMap {
    keys: Arc<MapKeys>,
    values: Arc<Vec<f32>>,
    offset: usize,
}

impl FloatMap {
    /// Build a Float32 map from aligned keys and values. The last duplicate wins.
    pub fn from_entries(keys: MapKeys, values: Vec<f32>) -> Result<Self> {
        let sequence = MapSequence::from_columns(keys, 1, values)?;
        Ok(Self {
            keys: sequence.keys,
            values: sequence.values,
            offset: 0,
        })
    }

    pub fn keys(&self) -> &MapKeys {
        &self.keys
    }

    pub fn values(&self) -> &[f32] {
        &self.values[self.offset..self.offset + self.keys.len()]
    }
}

/// Sequence of maps with a shared key set. This stores typed keys and scalar
/// values, not a byte tensor or a sequence of tensors.
#[derive(Debug)]
pub struct MapSequence {
    keys: Arc<MapKeys>,
    rows: usize,
    values: Arc<Vec<f32>>,
}

impl MapSequence {
    /// Convert one entry per input column to map rows. Key order is canonical;
    /// when a key occurs twice, the last column wins.
    pub fn from_columns(keys: MapKeys, rows: usize, values: Vec<f32>) -> Result<Self> {
        fn order<T: Ord>(keys: Vec<T>) -> (Vec<T>, Vec<usize>) {
            keys.into_iter()
                .enumerate()
                .map(|(index, key)| (key, index))
                .collect::<BTreeMap<_, _>>()
                .into_iter()
                .unzip()
        }

        let columns = keys.len();
        if rows.checked_mul(columns) != Some(values.len()) {
            return Err(TensorError::Internal(format!(
                "map sequence with {rows} rows and {columns} columns needs one value per cell; got {} values",
                values.len()
            )));
        }
        let (keys, indices) = match keys {
            MapKeys::Int64(keys) => {
                let (keys, order) = order(keys);
                (MapKeys::Int64(keys), order)
            }
            MapKeys::String(keys) => {
                let (keys, order) = order(keys);
                (MapKeys::String(keys), order)
            }
        };
        let values = if indices.iter().copied().eq(0..columns) {
            values
        } else {
            let mut mapped = Vec::new();
            mapped.try_reserve_exact(rows * indices.len()).map_err(|error| {
                TensorError::Internal(format!(
                    "cannot allocate map values for {rows} rows and {} keys: {error}; reduce batch size",
                    indices.len()
                ))
            })?;
            for row in values.chunks_exact(columns) {
                mapped.extend(indices.iter().map(|&index| row[index]));
            }
            mapped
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
    pub fn at(&self, index: i64) -> SequenceResult<FloatMap> {
        let row = resolve_index("MapSequence::at", index, self.rows, false)?;
        Ok(FloatMap {
            keys: Arc::clone(&self.keys),
            values: Arc::clone(&self.values),
            offset: row * self.keys.len(),
        })
    }
}
