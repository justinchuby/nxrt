use super::*;
use nxrt_ir::ml_maps::{CastMap, Labels};
use nxrt_ir::onnx::type_proto::Value as OnnxType;
use nxrt_tensor::map_sequence::{MapKeys, MapSequence};

pub(super) fn is_map(value: &nxrt_ir::Value) -> bool {
    matches!(
        value
            .declared_type
            .as_ref()
            .and_then(|tp| tp.value.as_ref()),
        Some(OnnxType::MapType(_))
    )
}

pub(super) fn float_map_key_dtype(value: &nxrt_ir::Value) -> Option<DataType> {
    let Some(OnnxType::MapType(map)) = value.declared_type.as_ref()?.value.as_ref() else {
        return None;
    };
    let Some(OnnxType::TensorType(element)) = map.value_type.as_ref()?.value.as_ref() else {
        return None;
    };
    if element.elem_type != DataType::Float32.to_onnx()
        || element
            .shape
            .as_ref()
            .is_some_and(|shape| !shape.dim.is_empty())
    {
        return None;
    }
    DataType::from_onnx(map.key_type)
        .filter(|dtype| matches!(dtype, DataType::Int64 | DataType::String))
}

impl Executor {
    pub(super) fn exec_cast_map(
        &mut self,
        node_id: NodeId,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        external: &ExternalBindings<'_>,
    ) -> Result<()> {
        let fail = |reason| RuntimeError::SequenceOp {
            op: "CastMap".into(),
            reason,
        };
        let node = self.graph.node(node_id);
        let spec = CastMap::parse(node).map_err(fail)?;
        let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
            return Err(fail("bind one map input and one tensor output".into()));
        };
        let map = external.map_input(*input).ok_or_else(|| {
            fail(format!(
                "map value#{} is missing; bind it via run_outputs_with_maps",
                input.0
            ))
        })?;
        let MapKeys::Int64(keys) = map.keys() else {
            return Err(fail("CastMap requires Int64 map keys".into()));
        };
        let mut values = nxrt_ep_ops::ml_maps::cast_float_map(spec, keys, map.values())?;
        // Honor the schema's documented vector shape when the model declares
        // it, otherwise retain the legacy runtime's one-row tensor convention.
        if self.value_shapes[output]
            .as_ref()
            .is_some_and(|shape| shape.len() == 1)
        {
            values.shape.remove(0);
        }
        self.store_managed_host_output("CastMap", *output, values, resolved, external)
    }

    pub(super) fn exec_zip_map(
        &mut self,
        node_id: NodeId,
        resolved: &FastMap<ValueId, Vec<usize>>,
        external: &ExternalBindings<'_>,
    ) -> Result<()> {
        let fail = |reason| RuntimeError::SequenceOp {
            op: "ZipMap".into(),
            reason,
        };
        let node = self.graph.node(node_id);
        let labels = Labels::zip_map(node).map_err(fail)?;
        let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
            return Err(fail(
                "bind one score input and one map-sequence output".into(),
            ));
        };
        let shape = resolved.get(input).ok_or_else(|| {
            fail(format!(
                "score value#{} has no shape; bind a Float32 input",
                input.0
            ))
        })?;
        let (rows, columns) = match *shape.as_slice() {
            [columns] => (1, columns),
            [rows, columns] => (rows, columns),
            _ => {
                return Err(fail(format!(
                    "bind a [classes] or [batch, classes] score tensor, got {shape:?}"
                )));
            }
        };
        if self.value_dtypes[input] != DataType::Float32 || columns != labels.count() {
            return Err(fail(format!(
                "bind one Float32 score per label; got {:?} {shape:?} for {} keys",
                self.value_dtypes[input],
                labels.count()
            )));
        }
        let bytes = self.managed_host_input_bytes(*input, shape, DataType::Float32, external)?;
        if rows.checked_mul(columns).and_then(|n| n.checked_mul(4)) != Some(bytes.len()) {
            return Err(fail(
                "score tensor bytes do not match its shape; bind a complete Float32 input".into(),
            ));
        }
        let mut scores = Vec::new();
        scores.try_reserve_exact(bytes.len() / 4).map_err(|error| {
            fail(format!("cannot allocate scores for {rows} maps with {columns} columns: {error}; reduce batch size"))
        })?;
        scores.extend(
            bytes
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("checked score width"))),
        );
        let keys = match labels {
            Labels::Ints(keys) => MapKeys::Int64(keys.to_vec()),
            Labels::Strings(keys) => MapKeys::String(
                keys.iter()
                    .map(|key| {
                        String::from_utf8(key.clone()).map_err(|error| {
                            fail(format!(
                                "invalid UTF-8 map key: {error}; provide UTF-8 labels"
                            ))
                        })
                    })
                    .collect::<Result<_>>()?,
            ),
        };
        self.map_sequences
            .insert(*output, MapSequence::from_columns(keys, rows, scores)?);
        Ok(())
    }

    pub(super) fn exec_dict_vectorizer(
        &mut self,
        node_id: NodeId,
        resolved: &mut FastMap<ValueId, Vec<usize>>,
        external: &ExternalBindings<'_>,
    ) -> Result<()> {
        let fail = |reason| RuntimeError::SequenceOp {
            op: "DictVectorizer".into(),
            reason,
        };
        let node = self.graph.node(node_id);
        let vocabulary = Labels::dict_vectorizer(node).map_err(fail)?;
        let ([Some(input)], [Some(output)]) = (node.inputs(), node.outputs()) else {
            return Err(fail("bind one map input and one tensor output".into()));
        };
        let map = external.map_input(*input).ok_or_else(|| {
            fail(format!(
                "map value#{} is missing; bind it via run_outputs_with_maps",
                input.0
            ))
        })?;
        let count = vocabulary.count();
        let bytes = count.checked_mul(4).ok_or_else(|| {
            fail("vocabulary output exceeds addressable size; reduce vocabulary width".into())
        })?;
        let mut output_bytes = Vec::new();
        output_bytes.try_reserve_exact(bytes).map_err(|error| {
            fail(format!(
                "cannot allocate {bytes} vocabulary output bytes: {error}; reduce vocabulary width"
            ))
        })?;
        let values = map.values();
        let mut seen = vec![false; values.len()];
        let mut append = |index: std::result::Result<usize, usize>| {
            let value = match index {
                Ok(index) => {
                    seen[index] = true;
                    values[index]
                }
                Err(_) => 0.0,
            };
            output_bytes.extend(value.to_le_bytes());
        };
        match (map.keys(), vocabulary) {
            (MapKeys::Int64(keys), Labels::Ints(vocabulary)) => {
                for key in vocabulary {
                    append(keys.binary_search(key));
                }
            }
            (MapKeys::String(keys), Labels::Strings(vocabulary)) => {
                for key in vocabulary {
                    append(keys.binary_search_by(|candidate| candidate.as_bytes().cmp(key)));
                }
            }
            _ => {
                return Err(fail(
                    "the vocabulary key type must match the input map keys".into(),
                ));
            }
        }
        if let Some(index) = seen.iter().position(|&found| !found) {
            return Err(fail(format!(
                "input map entry {index} in sorted key order is absent from the vocabulary; include every input map key in the vocabulary"
            )));
        }
        self.store_raw_tensor_output(
            *output,
            DataType::Float32,
            vec![1, count],
            &output_bytes,
            resolved,
            external,
        )
    }
}
