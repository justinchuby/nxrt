//! External initializer path-safety and mmap tests.

use std::path::Path;

use nxrt_ir::WeightRef;
use nxrt_loader::proto::onnx;
use nxrt_loader::{LoaderError, load_model_bytes_with_weights};
use prost::Message;

fn external_model(location: &str, offset: usize, length: usize) -> Vec<u8> {
    let initializer = onnx::TensorProto {
        name: "weight".to_string(),
        data_type: 2, // UINT8
        dims: vec![length as i64],
        external_data: vec![
            onnx::StringStringEntryProto {
                key: "location".to_string(),
                value: location.to_string(),
            },
            onnx::StringStringEntryProto {
                key: "offset".to_string(),
                value: offset.to_string(),
            },
            onnx::StringStringEntryProto {
                key: "length".to_string(),
                value: length.to_string(),
            },
        ],
        data_location: onnx::tensor_proto::DataLocation::External as i32,
        ..Default::default()
    };
    onnx::ModelProto {
        ir_version: 8,
        opset_import: vec![onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 21,
        }],
        graph: Some(onnx::GraphProto {
            name: "external_weight".to_string(),
            initializer: vec![initializer],
            ..Default::default()
        }),
        ..Default::default()
    }
    .encode_to_vec()
}

fn assert_path_rejected(location: &str) {
    let error = load_model_bytes_with_weights(
        &external_model(location, 0, 1),
        Path::new(env!("CARGO_TARGET_TMPDIR")),
        &Default::default(),
    )
    .expect_err("unsafe external-data path must be rejected");

    assert!(matches!(
        error,
        LoaderError::ExternalDataPath { path, .. } if path == location
    ));
}

#[test]
fn external_data_rejects_parent_traversal() {
    assert_path_rejected("../escape.bin");
}

#[cfg(unix)]
#[test]
fn external_data_rejects_absolute_path() {
    assert_path_rejected("/etc/passwd");
}

#[test]
fn external_data_rejects_embedded_parent_traversal() {
    assert_path_rejected("subdir/nested/../../../escape.bin");
}

#[test]
fn external_data_mmaps_safe_relative_paths() {
    let model_dir =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join("external_data_mmaps_safe_relative_paths");
    let _ = std::fs::remove_dir_all(&model_dir);
    std::fs::create_dir_all(model_dir.join("subdir")).expect("create external-data test directory");

    for (location, payload) in [
        ("weights.bin", b"top-level".as_slice()),
        ("subdir/weights.bin", b"nested".as_slice()),
    ] {
        std::fs::write(model_dir.join(location), payload).expect("write external-data test file");
        let (graph, store) = load_model_bytes_with_weights(
            &external_model(location, 0, payload.len()),
            &model_dir,
            &Default::default(),
        )
        .expect("safe relative external-data path must resolve");
        let weight = graph
            .initializers()
            .values()
            .next()
            .expect("external initializer must be present");

        assert_eq!(store.bytes(weight), Some(payload));
        assert!(matches!(
            weight,
            WeightRef::External { path, .. } if path == &model_dir.join(location)
        ));
    }
}

#[test]
fn external_data_maps_a_slice_inside_safetensors() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("external_safetensors_slice");
    std::fs::create_dir_all(&dir).expect("create model directory");
    let header = format!(
        "{:64}",
        r#"{"table":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}"#
    );
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    let offset = file.len() + 2;
    file.extend_from_slice(b"abcdefgh");
    let location = "model.safetensors";
    std::fs::write(dir.join(location), file).expect("write SafeTensors file");
    let (graph, store) = load_model_bytes_with_weights(
        &external_model(location, offset, 4),
        &dir,
        &Default::default(),
    )
    .expect("resolve a non-page-aligned slice of the original tensor");
    let weight = graph.initializers().values().next().expect("table slice");
    assert_eq!(store.bytes(weight), Some(b"cdef".as_slice()));
    assert!(matches!(weight, WeightRef::External { .. }));
}

#[cfg(feature = "protojson")]
#[test]
fn protojson_external_range_and_path_confinement() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("weights.bin"), b"xxdatazz").unwrap();
    let path = root.path().join("model.onnx.json");
    let document = r#"{"irVersion":"8","opsetImport":[{"version":"21"}],"graph":{"name":"external_weight","initializer":[{"name":"weight","dataType":2,"dims":["4"],"dataLocation":"EXTERNAL","externalData":[{"key":"location","value":"weights.bin"},{"key":"offset","value":"2"},{"key":"length","value":"4"}]}]}}"#;
    std::fs::write(&path, document).unwrap();
    let (graph, store) = nxrt_loader::load_model_with_weights(&path, &Default::default()).unwrap();
    let weight = graph.initializers().values().next().unwrap();
    assert_eq!(store.bytes(weight), Some(b"data".as_slice()));
    std::fs::write(&path, document.replace("weights.bin", "../escape.bin")).unwrap();
    assert!(matches!(
        nxrt_loader::load_model_with_weights(&path, &Default::default()),
        Err(LoaderError::ExternalDataPath { .. })
    ));
}
