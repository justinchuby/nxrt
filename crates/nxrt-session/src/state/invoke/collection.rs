//! Container signatures are independent of state lineages. Keep the
//! executor's typed storage through inspection, recovery and publication.
use super::*;
use nxrt_ir::onnx::type_proto::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectionType {
    Sequence {
        element: DataType,
    },
    /// The executor's map sequence stores scalar Float32 scores.
    MapSequence {
        key: DataType,
    },
}

impl CollectionType {
    pub(super) fn declared(port: &nxrt_ir::Value) -> Option<Self> {
        let dtype = |id| DataType::from_onnx(id).filter(|&ty| ty != DataType::Undefined);
        let ty = port.declared_type.as_ref()?.value.as_ref()?;
        let Value::SequenceType(sequence) = ty else {
            return None;
        };
        match sequence.elem_type.as_ref()?.value.as_ref()? {
            Value::TensorType(t) => Some(Self::Sequence {
                element: dtype(t.elem_type)?,
            }),
            Value::MapType(map) => {
                let key = dtype(map.key_type)?;
                let Value::TensorType(t) = map.value_type.as_ref()?.value.as_ref()? else {
                    return None;
                };
                (matches!(key, DataType::String | DataType::Int64)
                    && dtype(t.elem_type)? == DataType::Float32
                    && t.shape.as_ref().is_none_or(|s| s.dim.is_empty()))
                .then_some(Self::MapSequence { key })
            }
            _ => None,
        }
    }
}

impl InvocationPort {
    pub(super) fn check_output(&self, value: &SessionOutput) -> Result<()> {
        let actual = match value {
            SessionOutput::Tensor(t) => {
                if matches!(self.kind, InvocationType::Tensor { dtype, .. } if dtype == t.dtype) {
                    return Ok(());
                }
                return Err(rejected(format!(
                    "output {:?} declared {:?}, got tensor {:?}. Check the provider signature",
                    self.name, self.kind, t.dtype
                )));
            }
            SessionOutput::Sequence(seq) => CollectionType::Sequence {
                element: seq.elem_dtype(),
            },
            SessionOutput::MapSequence(seq) => CollectionType::MapSequence {
                key: seq.keys().dtype(),
            },
            SessionOutput::Map(_) => {
                return Err(rejected(format!(
                    "unexpected standalone map at output {:?}, return a sequence of maps or use run_outputs_with_maps for a map input",
                    self.name
                )));
            }
        };
        if !matches!(self.kind, InvocationType::Collection(expected) if expected == actual) {
            return Err(rejected(format!(
                "output {:?} declared {:?}, got {actual:?}. Align the graph declaration and provider output",
                self.name, self.kind
            )));
        }
        Ok(())
    }
}
