use super::{Admission, SourceTensor, Weights, gelu_exact, write_mapped_checkpoint};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_muse_vision_projector_checkpoint};
use serde_json::json;
use std::{fs, sync::Arc};

const FC1: &str = "vision_adapter.fc1.weight";
const FC2: &str = "vision_adapter.fc2.weight";
const OUT: &str = "vision_projection.weight";
const FOREIGN: &str = "vision_tower.patch_embed.weight";

#[test]
fn muse_vision_projector_preserves_both_activations_and_final_rms() {
    for (model, class, wrapped) in [
        ("muse_glimmer", "MuseGlimmerModel", false),
        ("muse_spark", "MuseSparkForConditionalGeneration", true),
    ] {
        let root = tempfile::tempdir().unwrap();
        let dtype = if wrapped {
            DataType::BFloat16
        } else {
            DataType::Float32
        };
        let prefix = if wrapped { "model." } else { "" };
        let round = |v| {
            if wrapped {
                bf16::from_f32(v).to_f32()
            } else {
                v
            }
        };
        let config = json!({
            "model_type":model,"architectures":[class],
            "dtype":if wrapped {"bfloat16"} else {"float32"},
            "out_hidden_size":2,"projector_hidden_size":3,
            "text_config":{"hidden_size":4,"rms_norm_eps":0.0004},
        });
        let weights: Weights = [
            (FC1, vec![3, 2]),
            (FC2, vec![3, 3]),
            (OUT, vec![4, 3]),
            (FOREIGN, vec![1]),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (name, shape))| {
            let values = (0..shape.iter().product())
                .map(|j| round(((i * 7 + j * 11 + 2) as f32 * 0.31).sin() * 0.9))
                .collect();
            (name.to_owned(), SourceTensor { shape, values })
        })
        .collect();
        let encode = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect()
        };
        if wrapped {
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            for (key, tensor) in &weights {
                let start = data.len();
                data.extend(encode(&tensor.values));
                header.insert(
                    format!("{prefix}{key}"),
                    json!({"dtype":"BF16","shape":tensor.shape,"data_offsets":[start,data.len()]}),
                );
            }
            let mut header = serde_json::to_vec(&header).unwrap();
            header.resize(header.len().next_multiple_of(8), b' ');
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(data);
            fs::write(root.path().join("model.safetensors"), bytes).unwrap();
            fs::write(
                root.path().join("config.json"),
                serde_json::to_vec(&config).unwrap(),
            )
            .unwrap();
        } else {
            write_mapped_checkpoint(root.path(), &weights, &config, |n| Some(n.into()), &[]);
        }
        let m = import_muse_vision_projector_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!((m.input_width, m.output_width, m.dtype), (2, 4, dtype));
        assert_eq!(m.graph.opset_import(""), Some(29));
        assert!(m.graph.nodes().values().all(|n| n.is_default_domain()));
        assert!(
            m.weights
                .named_initializer(&format!("{prefix}{FOREIGN}"))
                .is_none()
        );
        let param = m
            .weights
            .named_initializer(&format!("{prefix}{FC1}"))
            .unwrap();
        assert_eq!(
            m.weights
                .external_mmap_provenance(param.weight())
                .unwrap()
                .2,
            6 * if wrapped { 2 } else { 4 }
        );
        let affine = |name: &str, x: &[f32]| {
            weights[name]
                .values
                .chunks_exact(x.len())
                .map(|row| round(row.iter().zip(x).map(|(a, b)| a * b).sum()))
                .collect::<Vec<_>>()
        };
        let input: Vec<_> = [1., -0.5, 0., 0., -0.6, 1.3]
            .into_iter()
            .map(round)
            .collect();
        let expected: Vec<_> = input
            .chunks_exact(2)
            .flat_map(|x| {
                let mut x = x.to_vec();
                for name in [FC1, FC2] {
                    x = affine(name, &x)
                        .into_iter()
                        .map(|v| round(gelu_exact(v)))
                        .collect();
                }
                let x = affine(OUT, &x);
                let inv = (x.iter().map(|v| v * v).sum::<f32>() / 4. + 0.0004)
                    .sqrt()
                    .recip();
                x.into_iter().map(|v| round(v * inv)).collect::<Vec<_>>()
            })
            .collect();
        let x = if wrapped {
            Tensor::from_raw(dtype, vec![3, 2], &encode(&input)).unwrap()
        } else {
            Tensor::from_f32(&[3, 2], &input).unwrap()
        };
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(m.graph.clone(), m.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let out = session.run(&[("image_features", &x)]).unwrap();
            assert_eq!(session.outputs()[0].name, "projected_features");
            assert_eq!(out[0].shape, [3, 4]);
            assert_eq!(out[0].dtype, dtype);
            let actual = if wrapped {
                out[0]
                    .as_bytes()
                    .chunks_exact(2)
                    .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f32())
                    .collect()
            } else {
                out[0].to_vec_f32()
            };
            assert_eq!(actual.len(), expected.len());
            for (a, &b) in actual.into_iter().zip(&expected) {
                let tolerance = if wrapped { 0.012 } else { 3e-5 };
                assert!(
                    (a - b).abs() <= tolerance,
                    "{model} {optimization}: got {a}, expected {b}"
                );
            }
        }
    }
}
