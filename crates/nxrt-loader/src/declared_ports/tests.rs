use super::*;
use onnx::type_proto;
use std::{
    num::NonZeroUsize,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "nxrt-declared-ports-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}
fn tensor(shape: Option<onnx::TensorShapeProto>) -> onnx::TypeProto {
    onnx::TypeProto {
        value: Some(type_proto::Value::TensorType(type_proto::Tensor {
            // The declaration reader must not be limited by an ORT dtype enum.
            elem_type: 11,
            shape,
        })),
        ..Default::default()
    }
}
fn port(name: &str, declared_type: Option<onnx::TypeProto>) -> onnx::ValueInfoProto {
    onnx::ValueInfoProto {
        name: name.into(),
        r#type: declared_type,
        ..Default::default()
    }
}
fn model(graph: onnx::GraphProto) -> Vec<u8> {
    onnx::ModelProto {
        ir_version: 9,
        graph: Some(graph),
        ..Default::default()
    }
    .encode_to_vec()
}
#[test]
fn declarations_preserve_rank_symbols_zero_unset_and_missing_types() {
    use onnx::tensor_shape_proto::{Dimension, dimension::Value};
    let shaped = tensor(Some(onnx::TensorShapeProto {
        dim: vec![
            Dimension {
                value: Some(Value::DimParam("batch".into())),
                ..Default::default()
            },
            Dimension {
                value: Some(Value::DimValue(0)),
                ..Default::default()
            },
            Dimension::default(),
        ],
    }));
    let unknown = tensor(None);
    let scalar = tensor(Some(onnx::TensorShapeProto { dim: vec![] }));
    let bytes = model(onnx::GraphProto {
        input: vec![
            port("shaped", Some(shaped.clone())),
            port("unknown", Some(unknown.clone())),
            port("scalar", Some(scalar.clone())),
            port("untyped", None),
        ],
        output: vec![port("result", Some(shaped.clone()))],
        ..Default::default()
    });
    let declarations = declared_graph_ports(&bytes, &OnnxLoadLimits::default()).unwrap();
    assert_eq!(
        declarations
            .inputs
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        ["shaped", "unknown", "scalar", "untyped"]
    );
    assert_eq!(declarations.inputs[0].declared_type, Some(shaped.clone()));
    assert_eq!(declarations.inputs[1].declared_type, Some(unknown));
    assert_eq!(declarations.inputs[2].declared_type, Some(scalar));
    assert_eq!(declarations.inputs[3].declared_type, None);
    assert_eq!(declarations.outputs[0].declared_type, Some(shaped));
    assert!(declarations.inputs.iter().all(|p| !p.has_initializer));
}
#[test]
fn declarations_keep_non_dense_types_and_dense_sparse_initializer_inputs_without_weight_io() {
    let directory = Directory::new();
    let path = directory.0.join("model.onnx");
    let text = r#"ir_version: 9
        graph {
          input { name: "dense" type { tensor_type { elem_type: 1 shape {} } } }
          input { name: "sparse" type { sparse_tensor_type { elem_type: 1 shape {} } } }
          input { name: "sequence" type { sequence_type { elem_type { tensor_type { elem_type: 1 shape {} } } } } }
          output { name: "result" type { sequence_type { elem_type { tensor_type { elem_type: 1 shape {} } } } } }
          initializer { name: "dense" data_type: 1 data_location: EXTERNAL
            external_data { key: "location" value: "missing-dense.bin" } }
          sparse_initializer { values { name: "sparse" dims: 1 data_type: 1 data_location: EXTERNAL
            external_data { key: "location" value: "missing-sparse.bin" } }
            indices { dims: 1 data_type: 7 int64_data: 0 } dims: 1 }
        }"#;
    let limits = OnnxLoadLimits::default();
    let bytes = crate::proto::textproto_to_binary(text, &limits).unwrap();
    std::fs::write(&path, &bytes).unwrap();
    let declarations = read_declared_graph_ports(&path, &limits).unwrap();
    assert_eq!(declarations, declared_graph_ports(&bytes, &limits).unwrap());
    assert_eq!(declarations.inputs.len(), 3);
    assert!(declarations.inputs[0].has_initializer);
    assert!(declarations.inputs[1].has_initializer);
    assert!(!declarations.inputs[2].has_initializer);
    assert!(matches!(
        declarations.inputs[1].declared_type.as_ref().unwrap().value,
        Some(type_proto::Value::SparseTensorType(_))
    ));
    assert!(matches!(
        declarations.inputs[2].declared_type.as_ref().unwrap().value,
        Some(type_proto::Value::SequenceType(_))
    ));
    assert_eq!(
        declarations.inputs[2].declared_type,
        declarations.outputs[0].declared_type
    );
    assert!(!directory.0.join("missing-dense.bin").exists());
    assert!(!directory.0.join("missing-sparse.bin").exists());
    let text_path = directory.0.join("model.textproto");
    std::fs::write(&text_path, text).unwrap();
    assert_eq!(
        read_declared_graph_ports(&text_path, &limits).unwrap(),
        declarations
    );
    let tiny = OnnxLoadLimits {
        text_bytes: NonZeroUsize::new(4).unwrap(),
        ..limits
    };
    assert!(matches!(
        read_declared_graph_ports(&text_path, &tiny),
        Err(LoaderError::LoadLimit {
            limit: "text_bytes",
            ..
        })
    ));
}
#[test]
fn skipped_inline_payloads_still_obey_admission_and_healthy_retry() {
    let directory = Directory::new();
    let path = directory.0.join("model.onnx");
    let bytes = model(onnx::GraphProto {
        input: vec![port("x", Some(tensor(None)))],
        initializer: vec![onnx::TensorProto {
            name: "unused_weight".into(),
            data_type: 1,
            dims: vec![16],
            raw_data: vec![0; 64],
            ..Default::default()
        }],
        ..Default::default()
    });
    std::fs::write(&path, &bytes).unwrap();
    let limits = OnnxLoadLimits {
        inline_tensor_bytes: NonZeroUsize::new(32).unwrap(),
        ..Default::default()
    };
    for result in [
        declared_graph_ports(&bytes, &limits),
        read_declared_graph_ports(&path, &limits),
    ] {
        assert!(matches!(
            result,
            Err(LoaderError::LoadLimit {
                limit: "inline_tensor_bytes",
                ..
            })
        ));
    }
    let healthy = OnnxLoadLimits::default();
    assert_eq!(
        read_declared_graph_ports(&path, &healthy).unwrap(),
        declared_graph_ports(&bytes, &healthy).unwrap()
    );
    let too_short = OnnxLoadLimits {
        binary_bytes: NonZeroUsize::new(bytes.len() - 1).unwrap(),
        ..healthy
    };
    assert!(matches!(
        read_declared_graph_ports(&path, &too_short),
        Err(LoaderError::LoadLimit {
            limit: "binary_bytes",
            ..
        })
    ));
}
#[test]
fn declaration_paths_keep_typed_io_errors_and_explain_empty_models() {
    let directory = Directory::new();
    let path = directory.0.join("missing.onnx");
    assert!(
        matches!(read_declared_graph_ports(&path, &OnnxLoadLimits::default()),
        Err(LoaderError::Io { path: actual, .. }) if actual == path)
    );
    std::fs::write(&path, []).unwrap();
    let error = read_declared_graph_ports(&path, &OnnxLoadLimits::default()).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("empty") && message.contains(&path.display().to_string()),
        "{message}"
    );
    assert!(matches!(
        declared_graph_ports(&[], &OnnxLoadLimits::default()),
        Err(LoaderError::GraphBuild(_))
    ));
}

// A source-format test. The loader does not decide execution support.
mod opaque {
    use super::*;
    use crate::{Model, encode_model, load_model_ir_bytes};

    const DOMAIN: &str = "pkg.nxrt.state";

    fn ty(domain: &str, name: &str) -> onnx::TypeProto {
        onnx::TypeProto {
            value: Some(type_proto::Value::OpaqueType(type_proto::Opaque {
                domain: domain.into(),
                name: name.into(),
            })),
            ..Default::default()
        }
    }

    fn fixture() -> onnx::ModelProto {
        let cache = |name| port(name, Some(ty(DOMAIN, "KVCache")));
        let row = |name| {
            port(
                name,
                Some(onnx::TypeProto {
                    value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                        elem_type: 1,
                        shape: Some(onnx::TensorShapeProto {
                            dim: (0..4)
                                .map(|_| onnx::tensor_shape_proto::Dimension {
                                    value: Some(
                                        onnx::tensor_shape_proto::dimension::Value::DimValue(1),
                                    ),
                                    ..Default::default()
                                })
                                .collect(),
                        }),
                    })),
                    ..Default::default()
                }),
            )
        };
        let node = |op: &str, inputs: &[&str], output: &str| onnx::NodeProto {
            domain: DOMAIN.into(),
            op_type: op.into(),
            input: inputs.iter().map(|s| s.to_string()).collect(),
            output: vec![output.into()],
            ..Default::default()
        };
        onnx::ModelProto {
            ir_version: 14,
            opset_import: [("", 29), (DOMAIN, 2)]
                .map(|(domain, version)| onnx::OperatorSetIdProto {
                    domain: domain.into(),
                    version,
                })
                .to_vec(),
            graph: Some(onnx::GraphProto {
                name: "state_edges".into(),
                input: vec![row("k"), cache("previous"), row("v"), row("q")],
                node: vec![
                    node("KVAppend", &["previous", "k", "v"], "middle"),
                    node("KVAttention", &["q", "middle"], "first"),
                    node("KVAppend", &["middle", "k", "v"], "next"),
                    node("KVAttention", &["q", "middle"], "second"),
                ],
                value_info: vec![cache("middle")],
                output: vec![row("second"), cache("next"), row("first")],
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn qualified_ports_and_shared_intermediate_survive_region_export_without_a_manifest() {
        let mut bytes = fixture().encode_to_vec();
        for _ in 0..2 {
            let declarations = declared_graph_ports(&bytes, &Default::default()).unwrap();
            for port in [&declarations.inputs[1], &declarations.outputs[1]] {
                let opaque = port.declared_type.as_ref().unwrap().opaque_type().unwrap();
                assert_eq!((&*opaque.domain, &*opaque.name), (DOMAIN, "KVCache"));
                assert!(!port.has_initializer);
            }
            let graph = load_model_ir_bytes(&bytes, &Default::default()).unwrap();
            assert!(graph.model_metadata_props.is_empty());
            assert_eq!(graph.ir_version, Some(14));
            assert_eq!(graph.opset_import(DOMAIN), Some(2));
            let previous = graph.inputs()[1];
            let next = graph.outputs()[1];
            let append = graph.value(next).producer().unwrap();
            let middle = graph.node(append).inputs()[0].unwrap();
            assert_eq!(graph.consumers(middle).len(), 3);
            for (id, name) in [(previous, "previous"), (middle, "middle"), (next, "next")] {
                let v = graph.value(id);
                assert_eq!(v.name.as_deref(), Some(name));
                assert_eq!(v.declared_type, Some(ty(DOMAIN, "KVCache")));
                assert!(v.tensor_dtype().is_none() && v.tensor_shape().is_none());
            }
            for (i, name) in [(0, "second"), (2, "first")] {
                let output = graph.value(graph.outputs()[i]);
                assert_eq!(output.name.as_deref(), Some(name));
                assert_eq!(
                    graph.node(output.producer().unwrap()).inputs()[1],
                    Some(middle)
                );
            }
            let region = graph
                .isolate_region(
                    &graph.topological_order().unwrap(),
                    graph.inputs(),
                    graph.outputs(),
                )
                .unwrap();
            bytes = encode_model(&Model::new(&region)).unwrap();
        }
    }

    #[test]
    fn missing_hints_cannot_erase_tensor_evidence() {
        let mut model = fixture();
        let graph = model.graph.as_mut().unwrap();
        graph.value_info.push(port("next", None));
        graph.value_info.push(port("next", Some(tensor(None))));
        let err = load_model_ir_bytes(&model.encode_to_vec(), &Default::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("next") && err.contains("KVCache"), "{err}");

        let mut model = fixture();
        let graph = model.graph.as_mut().unwrap();
        graph.value_info.push(port("first", None));
        let loaded = load_model_ir_bytes(&model.encode_to_vec(), &Default::default()).unwrap();
        let first = loaded.value(loaded.outputs()[2]);
        assert_eq!(first.tensor_dtype(), Some(nxrt_ir::DataType::Float32));
        assert_eq!(first.rank(), Some(4));
    }

    #[test]
    fn opaque_output_cannot_retype_a_tensor_initializer() {
        let mut model = fixture();
        let graph = model.graph.as_mut().unwrap();
        graph.initializer.push(onnx::TensorProto {
            name: "seed".into(),
            data_type: 1,
            float_data: vec![0.],
            ..Default::default()
        });
        graph.output.push(port("seed", Some(ty(DOMAIN, "KVCache"))));
        let err = load_model_ir_bytes(&model.encode_to_vec(), &Default::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("seed") && err.contains("KVCache"), "{err}");
    }

    #[test]
    fn a_hint_cannot_hide_or_retype_an_opaque_boundary() {
        for conflict in [ty("other", "KVCache"), ty(DOMAIN, "RNGState"), tensor(None)] {
            for name in ["previous", "next"] {
                let mut model = fixture();
                model
                    .graph
                    .as_mut()
                    .unwrap()
                    .value_info
                    .push(port(name, Some(conflict.clone())));
                let err = load_model_ir_bytes(&model.encode_to_vec(), &Default::default())
                    .unwrap_err()
                    .to_string();
                assert!(
                    err.contains(name) && err.contains("KVCache") && err.contains("qualified type"),
                    "{err}"
                );
            }
        }
        for hint in [
            None,
            Some(onnx::TypeProto::default()),
            Some(ty(DOMAIN, "KVCache")),
        ] {
            let mut model = fixture();
            model
                .graph
                .as_mut()
                .unwrap()
                .value_info
                .push(port("next", hint));
            let graph = load_model_ir_bytes(&model.encode_to_vec(), &Default::default()).unwrap();
            assert_eq!(
                graph.value(graph.outputs()[1]).declared_type,
                Some(ty(DOMAIN, "KVCache"))
            );
        }
    }
}

#[test]
fn inspect_external_dense_and_sparse_without_opening_payloads() {
    let external = |name: &str| onnx::TensorProto {
        name: name.into(),
        data_location: onnx::tensor_proto::DataLocation::External as i32,
        external_data: vec![onnx::StringStringEntryProto {
            key: "location".into(),
            value: "absent.bin".into(),
        }],
        ..Default::default()
    };
    let data = onnx::ModelProto {
        ir_version: 8,
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(onnx::GraphProto {
            initializer: vec![external("w")],
            sparse_initializer: vec![onnx::SparseTensorProto {
                values: Some(external("v")),
                indices: Some(external("i")),
                ..Default::default()
            }],
            input: vec![port("v", None)],
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec();
    let source = declared_graph_ports(&data, &Default::default()).unwrap();
    assert_eq!(source.ir_version, 8);
    assert_eq!(source.opset_imports[0].version, 17);
    assert_eq!(source.external_initializer_tensors, 3);
    assert!(source.inputs[0].has_initializer);
}
