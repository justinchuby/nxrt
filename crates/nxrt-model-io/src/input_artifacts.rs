//! Immutable tensor inputs of the selected workflow. Shape and element type
//! come from its port contract. The member contains ONNX raw_data bytes.
use crate::{DataType, ModelIoError, Result, Value, dtype::workflow_value_dtype};
use nxrt_loader::OnnxLoadLimits;
use nxrt_metadata::{TensorDimension, WorkflowInputSource, WorkflowSpec};
use std::{collections::BTreeMap, io::Read, path::Path, sync::Arc};

#[derive(Clone, Default)]
pub(crate) struct InputArtifacts(BTreeMap<String, TensorSource>);

#[derive(Clone)]
struct TensorSource {
    bytes: Arc<Vec<u8>>,
    shape: Vec<i64>,
    dtype: DataType,
}

/// One package selection can bind a member several times. Each binding
/// can become writable, even when its immutable source is already admitted.
pub(crate) struct InputArtifactScope {
    available: usize,
    binary_limit: usize,
    members: BTreeMap<String, Arc<Vec<u8>>>,
}

impl InputArtifactScope {
    pub(crate) fn new(limits: &OnnxLoadLimits) -> Self {
        Self {
            available: limits.inline_tensor_bytes.get(),
            binary_limit: limits.binary_bytes.get(),
            members: BTreeMap::new(),
        }
    }

    pub(crate) fn load(
        &mut self,
        workflow: &WorkflowSpec,
        mut read: impl FnMut(&str, &str, usize) -> Result<Vec<u8>>,
    ) -> Result<InputArtifacts> {
        let mut result = InputArtifacts::default();
        for (name, input) in &workflow.inputs {
            let WorkflowInputSource::Artifact { path } = &input.source else {
                continue;
            };
            let field = format!("workflow input {name:?} artifact {path:?}");
            if !nxrt_metadata::schema::is_package_artifact_path(path) {
                return Err(ModelIoError::InvalidArgument(format!(
                    "{field} requires a portable package-relative path"
                )));
            }
            if !input.required || input.default.is_some() || input.present_as.is_some() {
                return Err(ModelIoError::InvalidArgument(format!(
                    "{field} is supplied by the package, declare a required input without default or present_as"
                )));
            }
            let (shape, dtype) = layout(&field, &input.contract)?;
            let size = Value::checked_element_count(&shape)?
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| {
                    ModelIoError::InvalidArgument(format!(
                        "{field} byte size overflows, reduce the declared shape"
                    ))
                })?;
            // Count a member per declared input. Even shared source bytes can
            // materialize multiple independent tensor values on one turn.
            let available = self.available;
            self.available = available.checked_sub(size).ok_or_else(|| ModelIoError::InvalidArgument(format!(
                "{field} needs {size} bytes with {available} left, reduce the input tensors or raise inline_tensor_bytes"
            )))?;
            if size > self.binary_limit {
                return Err(ModelIoError::InvalidArgument(format!(
                    "{field} needs {size} bytes, reduce its size or raise binary_bytes"
                )));
            }
            let bytes = match self.members.entry(path.clone()) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => {
                    let bytes = read(path, &field, size).map_err(|err|
                        ModelIoError::InvalidArgument(format!("read {field} as exactly {size} raw bytes, check the packaged member: {err}")))?;
                    e.insert(Arc::new(bytes))
                }
            };
            if bytes.len() != size {
                return Err(ModelIoError::InvalidArgument(format!(
                    "{field} must contain exactly {size} bytes for {dtype:?} {shape:?}, check the exported raw tensor"
                )));
            }
            if dtype == DataType::Bool && bytes.iter().any(|&b| b > 1) {
                return Err(ModelIoError::InvalidArgument(format!(
                    "{field} must encode each bool with one byte, 0 or 1"
                )));
            }
            result.0.insert(
                name.clone(),
                TensorSource {
                    bytes: Arc::clone(bytes),
                    shape,
                    dtype,
                },
            );
        }
        Ok(result)
    }
}

impl InputArtifacts {
    pub(crate) fn load(
        workflow: &WorkflowSpec,
        limits: &OnnxLoadLimits,
        read: impl FnMut(&str, &str, usize) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        InputArtifactScope::new(limits).load(workflow, read)
    }

    pub(crate) fn read_file(path: &Path, size: usize) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?
            .take((size as u64).saturating_add(1))
            .read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    pub(crate) fn bindings(&self) -> impl ExactSizeIterator<Item = (&str, &[u8])> {
        self.0
            .iter()
            .map(|(name, source)| (name.as_str(), source.bytes.as_slice()))
    }

    pub(crate) fn value(&self, name: &str) -> Result<Value> {
        let source = self.0.get(name).ok_or_else(|| ModelIoError::InvalidArgument(format!(
            "workflow input {name:?} has no admitted artifact, load the selected package with its assets"
        )))?;
        // A Value can become a writable carry. Never alias package bytes into
        // a worker, even if the first consumer is read-only.
        Value::from_raw_bytes(source.bytes.as_ref().clone(), &source.shape, source.dtype)
    }

    pub(crate) fn shared_with(&self, original: &WorkflowSpec, next: &WorkflowSpec) -> Self {
        Self(
            self.0
                .iter()
                .filter(|(name, _)| original.inputs.get(*name) == next.inputs.get(*name))
                .map(|(name, src)| (name.clone(), src.clone()))
                .collect(),
        )
    }
}

fn layout(name: &str, contract: &nxrt_metadata::TensorContract) -> Result<(Vec<i64>, DataType)> {
    let shape = contract
        .shape
        .iter()
        .map(|dim| match dim {
            TensorDimension::Fixed(d) if *d >= 0 => Ok(*d),
            _ => Err(ModelIoError::InvalidArgument(format!(
                "{name} needs a fixed nonnegative shape for raw tensor bytes, got {dim:?}"
            ))),
        })
        .collect::<Result<_>>()?;
    Ok((shape, workflow_value_dtype(name, &contract.dtype)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_inputs() -> WorkflowSpec {
        let mut workflow = WorkflowSpec::default();
        for name in ["a", "b"] {
            workflow.inputs.insert(
                name.into(),
                serde_json::from_value(serde_json::json!({
                    "contract":{"dtype":"int32", "shape":[2]},
                    "source":{"kind":"artifact", "path":"init.raw"},
                    "role":{"kind":"opaque"}
                }))
                .unwrap(),
            );
        }
        workflow
    }

    #[test]
    fn shared_member_is_read_once_but_charged_per_binding() -> Result<()> {
        let w = two_inputs();
        let mut reads = 0;
        let mut limits = OnnxLoadLimits::default();
        let inputs = InputArtifacts::load(&w, &limits, |path, _, size| {
            reads += 1;
            assert_eq!((path, size), ("init.raw", 8));
            Ok(vec![0; size])
        })?;
        assert_eq!(reads, 1);
        assert!(Arc::ptr_eq(&inputs.0["a"].bytes, &inputs.0["b"].bytes));
        let mut sibling = w.clone();
        sibling.inputs.remove("b");
        let shared = inputs.shared_with(&w, &sibling);
        assert_eq!(shared.value("a")?.shape(), &[2]);
        assert!(shared.value("b").is_err());
        limits.inline_tensor_bytes = 15.try_into().unwrap();
        let err = InputArtifacts::load(&w, &limits, |_, _, n| Ok(vec![0; n]))
            .err()
            .unwrap();
        assert!(err.to_string().contains("inline_tensor_bytes"));
        limits.binary_bytes = 7.try_into().unwrap();
        let err = InputArtifacts::load(&w, &limits, |_, _, _| panic!("reject before read"))
            .err()
            .unwrap();
        assert!(err.to_string().contains("binary_bytes"));
        Ok(())
    }

    #[test]
    fn grouped_artifacts_share_reads_and_bound_all_private_values() -> Result<()> {
        let limits = OnnxLoadLimits {
            inline_tensor_bytes: 32.try_into().unwrap(),
            ..Default::default()
        };
        let mut scope = InputArtifactScope::new(&limits);
        let w = two_inputs();
        let first = scope.load(&w, |_, _, n| Ok(vec![0; n]))?;
        let second = scope.load(&w, |_, _, _| panic!("member already admitted"))?;
        assert!(Arc::ptr_eq(&first.0["a"].bytes, &second.0["b"].bytes));
        let err = scope
            .load(&w, |_, _, _| panic!("over budget"))
            .err()
            .unwrap();
        assert!(err.to_string().contains("inline_tensor_bytes"));
        Ok(())
    }

    #[test]
    fn tensor_admission_precedes_read_and_checks_every_use_of_a_member() {
        let mut w = two_inputs();
        let reject = |w: &WorkflowSpec| {
            InputArtifacts::load(w, &Default::default(), |_, _, _| {
                panic!("reject before read")
            })
            .err()
            .unwrap()
            .to_string()
        };
        w.inputs.get_mut("a").unwrap().contract.shape = vec![TensorDimension::Any];
        assert!(reject(&w).contains("fixed nonnegative"));
        w.inputs.get_mut("a").unwrap().contract.shape = vec![TensorDimension::Fixed(i64::MAX)];
        assert!(reject(&w).contains("byte size") || reject(&w).contains("address width"));
        w.inputs.get_mut("a").unwrap().required = false;
        assert!(reject(&w).contains("required input"));
        let mut w = two_inputs();
        let second = w.inputs.get_mut("b").unwrap();
        second.contract.dtype = "bool".into();
        second.contract.shape = vec![TensorDimension::Fixed(8)];
        let err = InputArtifacts::load(&w, &Default::default(), |_, _, n| Ok(vec![2; n]))
            .err()
            .unwrap();
        assert!(err.to_string().contains("encode each bool"), "{err}");
    }
}
