//! Typed Host storage for homogeneous sequences of scalar Float32 maps.

use std::collections::BTreeMap;

use crate::{Result, TensorError};

#[derive(Debug)]
pub enum MapKeys {
    Int64(Vec<i64>),
    String(Vec<String>),
}

impl MapKeys {
    fn len(&self) -> usize {
        match self {
            Self::Int64(keys) => keys.len(),
            Self::String(keys) => keys.len(),
        }
    }
}

/// Sequence of maps with a shared key set. This stores typed keys and scalar
/// values, not a byte tensor or a sequence of tensors.
#[derive(Debug)]
pub struct MapSequence {
    keys: MapKeys,
    rows: usize,
    values: Vec<f32>,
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
        Ok(Self { keys, rows, values })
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
}
