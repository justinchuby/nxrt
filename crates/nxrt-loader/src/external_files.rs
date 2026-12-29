//! Inspect the ModelProto's file requirements without mapping any weight data.
use crate::{
    LoaderError, OnnxLoadLimits,
    graph_builder::{checked_dims, decode_dtype},
    limits::TensorVisitor,
    proto::onnx,
    weights::external_initializer_reference,
};
use nxrt_ir::WeightRef;
use std::{collections::BTreeMap, path::Path};

/// Return model-relative files and their minimum lengths. This decodes the
/// admitted model, including inline data, but never opens an external file.
/// Includes unused functions and training graphs. Does not certify operator
/// support or discover operator-specific resources such as EPContext blobs.
pub fn read_external_files(
    path: impl AsRef<Path>,
    limits: &OnnxLoadLimits,
) -> Result<BTreeMap<String, u64>, LoaderError> {
    let bytes = crate::read_model_binary(path, limits)?;
    let model = crate::proto::decode_model(&bytes, limits)?;
    drop(bytes);
    let mut files = Files::default();
    files.model(&model)?;
    Ok(files.0)
}

#[derive(Default)]
struct Files(BTreeMap<String, u64>);

impl TensorVisitor for Files {
    fn tensor(&mut self, tensor: &onnx::TensorProto) -> Result<(), LoaderError> {
        if tensor.data_location != onnx::tensor_proto::DataLocation::External as i32 {
            if tensor.external_data.is_empty() && tensor.data_location == 0 {
                return Ok(());
            }
            return Err(LoaderError::GraphBuild(format!(
                "tensor {:?} has inconsistent data_location {}; declare EXTERNAL for external_data or remove the reference",
                tensor.name, tensor.data_location
            )));
        }
        let dtype = decode_dtype(tensor.data_type, || {
            format!("external tensor {:?}", tensor.name)
        })?;
        let dims = checked_dims(&tensor.dims, "external tensor")?;
        let WeightRef::External {
            path,
            offset,
            length,
            ..
        } = external_initializer_reference(tensor, dtype, dims, Path::new(""))?
        else {
            return Err(LoaderError::GraphBuild(
                "expected a file-backed external tensor; provide a location".into(),
            ));
        };
        // The loader admits ./ components. Collapse them before deduplication.
        let raw = path.to_str().ok_or_else(|| {
            LoaderError::GraphBuild(
                "external data location is not UTF-8; supply a portable relative path".into(),
            )
        })?;
        if raw.is_empty()
            || raw == "."
            || raw.ends_with('/')
            || raw.ends_with("/.")
            || raw.contains(['\\', ':'])
            || raw.chars().any(char::is_control)
        {
            return Err(LoaderError::ExternalDataPath {
                path: raw.into(),
                reason: "use a portable model-relative filename",
            });
        }
        let name = raw
            .split('/')
            .filter(|part| !matches!(*part, "" | "."))
            .collect::<Vec<_>>()
            .join("/");
        // external_initializer_reference checked the sum and tensor geometry.
        let end = (offset + length) as u64;
        let minimum = self.0.entry(name).or_default();
        *minimum = (*minimum).max(end);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost::Message;

    fn external(name: &str, offset: usize) -> onnx::TensorProto {
        onnx::TensorProto {
            data_type: 1,
            dims: vec![2],
            data_location: 1,
            external_data: vec![
                onnx::StringStringEntryProto {
                    key: "location".into(),
                    value: name.into(),
                },
                onnx::StringStringEntryProto {
                    key: "offset".into(),
                    value: offset.to_string(),
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn recursive_ranges_without_opening_missing_files() {
        let model = onnx::ModelProto {
            graph: Some(onnx::GraphProto {
                initializer: vec![external("./a.bin", 1)],
                sparse_initializer: vec![onnx::SparseTensorProto {
                    indices: Some(external("b.bin", 10)),
                    ..Default::default()
                }],
                node: vec![onnx::NodeProto {
                    attribute: vec![onnx::AttributeProto {
                        g: Some(onnx::GraphProto {
                            initializer: vec![external("a.bin", 12)],
                            ..Default::default()
                        }),
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            }),
            functions: vec![onnx::FunctionProto {
                attribute_proto: vec![onnx::AttributeProto {
                    tensors: vec![external("sub/c.bin", 0)],
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.onnx");
        std::fs::write(&path, model.encode_to_vec()).unwrap();
        let files = read_external_files(path, &Default::default()).unwrap();
        assert_eq!(
            files,
            BTreeMap::from([
                ("a.bin".into(), 20),
                ("b.bin".into(), 18),
                ("sub/c.bin".into(), 8)
            ])
        );
    }

    #[test]
    fn rejects_escapes_overflow_and_ambiguous_locations() {
        for name in [
            "../file",
            "/absolute",
            "folder/",
            "folder/.",
            "C:/bad",
            "bad\\path",
            ".",
            "bad\0name",
        ] {
            assert!(
                Files::default().tensor(&external(name, 0)).is_err(),
                "{name:?}"
            );
        }
        assert!(Files::default().tensor(&external("f", usize::MAX)).is_err());
        let mut t = external("f", 0);
        t.external_data.push(t.external_data[0].clone());
        assert!(Files::default().tensor(&t).is_err());
    }
}
