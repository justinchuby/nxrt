use super::{Admission, Weights, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_idefics3_connector_checkpoint};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const KEY: &str = "model.connector.modality_projection.proj.weight";

fn config(dtype: &str) -> Value {
    json!({
        "model_type": "idefics3", "architectures": ["Idefics3ForConditionalGeneration"],
        "torch_dtype": dtype, "scale_factor": 2,
        "vision_config": {"hidden_size": 2}, "text_config": {"hidden_size": 1}
    })
}

fn bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn write_bf16(root: &Path) -> Vec<u8> {
    let data = bf16(&[1., 0., 2., 0., 0., 1., 0., 0.]);
    let mut header = serde_json::to_vec(&json!({
        KEY: {"dtype": "BF16", "shape": [1, 8], "data_offsets": [0, data.len()]}
    }))
    .unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(&data);
    fs::write(root.join("config.json"), config("bfloat16").to_string()).unwrap();
    fs::write(root.join("model.safetensors"), bytes).unwrap();
    data
}

#[test]
fn idefics3_connector_preserves_patch_order_and_original_dtype() {
    for (name, dtype) in [
        ("float32", DataType::Float32),
        ("bfloat16", DataType::BFloat16),
    ] {
        let root = tempfile::tempdir().unwrap();
        let bytes = if dtype == DataType::Float32 {
            let values = [1f32, 0., 2., 0., 0., 1., 0., 0.];
            write_mapped_checkpoint(
                root.path(),
                &Weights::new(),
                &config(name),
                |key| Some(key.into()),
                &[(KEY, &[1, 8], &values)],
            );
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        } else {
            write_bf16(root.path())
        };
        let imported = import_idefics3_connector_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|err| panic!("{name}: {err:#}"));
        assert_eq!(imported.dtype, dtype);
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        let entry = imported.weights.named_initializer(KEY).unwrap();
        assert_eq!(entry.weight().dtype(), dtype);
        let (_, _, len) = imported
            .weights
            .external_mmap_provenance(entry.weight())
            .unwrap();
        assert_eq!(len, bytes.len());
        assert_eq!(imported.weights.bytes(entry.weight()).unwrap(), bytes);

        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            for side in [2, 4] {
                let shape = vec![2, side, side, 2];
                let pixels: Vec<_> = (0..shape.iter().product()).map(|i| i as f32).collect();
                let input = if dtype == DataType::Float32 {
                    Tensor::from_f32(&shape, &pixels).unwrap()
                } else {
                    Tensor::from_raw(dtype, shape, &bf16(&pixels)).unwrap()
                };
                let out = session.run(&[("vision_features", &input)]).unwrap();
                assert_eq!(out[0].dtype, dtype);
                assert_eq!(out[0].shape, [2, (side / 2) * (side / 2), 1]);
                let mut expected = Vec::new();
                for image in 0..2 {
                    for y in (0..side).step_by(2) {
                        for x in (0..side).step_by(2) {
                            let at = |dy, dx, c| {
                                pixels[((image * side + y + dy) * side + x + dx) * 2 + c]
                            };
                            expected.push(at(0, 0, 0) + 2. * at(0, 1, 0) + at(1, 0, 1));
                        }
                    }
                }
                if dtype == DataType::Float32 {
                    assert_eq!(out[0].to_vec_f32(), expected, "{dtype:?} {optimization}");
                } else {
                    assert_eq!(
                        out[0].as_bytes(),
                        bf16(&expected),
                        "{dtype:?} {optimization}"
                    );
                }
            }
        }
    }
}

#[test]
fn idefics3_connector_rejects_duplicate_or_biasful_source() {
    let root = tempfile::tempdir().unwrap();
    for (extra, shape, expected) in [
        (
            "connector.modality_projection.proj.weight",
            &[1, 8][..],
            "exactly one original",
        ),
        (
            "model.connector.modality_projection.proj.bias",
            &[1][..],
            "bias-free projection",
        ),
    ] {
        write_mapped_checkpoint(
            root.path(),
            &Weights::new(),
            &config("float32"),
            |key| Some(key.into()),
            &[
                (KEY, &[1, 8], &[1.; 8]),
                (extra, shape, &vec![0.; shape.iter().product()]),
            ],
        );
        let Err(err) = import_idefics3_connector_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        ) else {
            panic!("accepted {extra}");
        };
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
}
