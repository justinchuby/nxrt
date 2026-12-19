use super::*;
use nxrt_ir::zip_map::Labels;
use nxrt_tensor::map_sequence::{MapKeys, MapSequence};

impl Executor {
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
        let labels = Labels::parse(node).map_err(fail)?;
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
}
