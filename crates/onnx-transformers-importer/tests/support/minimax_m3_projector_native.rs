use super::{Admission, SourceTensor, Weights, gelu_exact, linear, write_mapped_checkpoint};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_minimax_m3_projector_checkpoint};
use serde_json::json;
use std::{fs, sync::Arc};

const PATCH: [&str; 2] = [
    "multi_modal_projector.linear_1",
    "multi_modal_projector.linear_2",
];
const MERGE: [&str; 2] = ["patch_merge_mlp.linear_1", "patch_merge_mlp.linear_2"];

#[test]
fn minimax_m3_projector_preserves_both_gelu_stages_and_original_ranges() {
    for legacy in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let mut config = json!({
            "model_type": "minimax_m3_vl",
            "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
            "vision_config": {"hidden_size": 2},
            "text_config": {"hidden_size": 3},
            "projector_hidden_size": 4,
        });
        if legacy {
            config["torch_dtype"] = json!("bfloat16");
            config["auto_map"] =
                json!({"AutoConfig":"configuration_minimax_m3_vl.MiniMaxM3VLConfig"});
            config["img_token_compression_config"] = json!({
                "image_token_compression_method":"patch_merge", "spatial_merge_size":2, "temporal_patch_size":2
            });
        } else {
            config["dtype"] = json!("float32");
            config["vision_config"]["spatial_merge_size"] = json!(2);
        }
        let round = |v| {
            if legacy {
                bf16::from_f32(v).to_f32()
            } else {
                v
            }
        };
        let mut weights = Weights::new();
        for (i, (key, out, inp)) in [
            (PATCH[0], 4, 2),
            (PATCH[1], 3, 4),
            (MERGE[0], 4, 12),
            (MERGE[1], 3, 4),
        ]
        .into_iter()
        .enumerate()
        {
            for (role, shape) in [("weight", vec![out, inp]), ("bias", vec![out])] {
                let values = (0..shape.iter().product())
                    .map(|j| round(((i * 7 + j * 11 + role.len() * 3) as f32 * 0.31).sin() * 0.6))
                    .collect();
                weights.insert(format!("{key}.{role}"), SourceTensor { shape, values });
            }
        }
        let unrelated = "language_model.embed_tokens.weight";
        weights.insert(
            unrelated.into(),
            SourceTensor {
                shape: vec![1],
                values: vec![0.5],
            },
        );
        if legacy {
            let mut header = serde_json::Map::new();
            let mut bytes = Vec::new();
            for (key, tensor) in &weights {
                let start = bytes.len();
                bytes.extend(
                    tensor
                        .values
                        .iter()
                        .flat_map(|&v| bf16::from_f32(v).to_le_bytes()),
                );
                header.insert(
                    key.clone(),
                    json!({"dtype":"BF16","shape":tensor.shape,"data_offsets":[start,bytes.len()]}),
                );
            }
            let mut header = serde_json::to_vec(&header).unwrap();
            header.resize(header.len().next_multiple_of(8), b' ');
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header);
            file.extend(bytes);
            fs::write(root.path().join("model.safetensors"), file).unwrap();
            fs::write(
                root.path().join("config.json"),
                serde_json::to_vec(&config).unwrap(),
            )
            .unwrap();
        } else {
            write_mapped_checkpoint(
                root.path(),
                &weights,
                &config,
                |key| {
                    Some(if let Some(suffix) = key.strip_prefix("patch_merge_mlp.") {
                        format!("model.multi_modal_projector.merge_{suffix}")
                    } else {
                        format!("model.{key}")
                    })
                },
                &[],
            );
        }
        let m = import_minimax_m3_projector_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(m.patches_per_output.get(), 4);
        assert_eq!(m.graph.opset_import(""), Some(29));
        assert!(m.graph.nodes().values().all(|n| n.is_default_domain()));
        let (key, foreign, dtype) = if legacy {
            (
                "patch_merge_mlp.linear_1.weight",
                unrelated,
                DataType::BFloat16,
            )
        } else {
            (
                "model.multi_modal_projector.merge_linear_1.weight",
                "model.language_model.embed_tokens.weight",
                DataType::Float32,
            )
        };
        assert_eq!(m.dtype, dtype);
        assert!(m.weights.named_initializer(foreign).is_none());
        let param = m.weights.named_initializer(key).unwrap();
        assert_eq!(
            m.weights
                .external_mmap_provenance(param.weight())
                .unwrap()
                .2,
            48 * if legacy { 2 } else { 4 }
        );

        let x: Vec<_> = (0..16).map(|j| round((j as f32 * 0.7).cos())).collect();
        let mlp = |[a, b]: [&str; 2], x: &[f32]| {
            let x: Vec<_> = linear(&weights, a, x)
                .into_iter()
                .map(|v| round(gelu_exact(round(v))))
                .collect();
            linear(&weights, b, &x)
                .into_iter()
                .map(round)
                .collect::<Vec<_>>()
        };
        let patches: Vec<_> = x.chunks_exact(2).flat_map(|x| mlp(PATCH, x)).collect();
        let expected: Vec<_> = patches
            .chunks_exact(12)
            .flat_map(|x| mlp(MERGE, x))
            .collect();
        let input = if legacy {
            let bytes: Vec<_> = x
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect();
            Tensor::from_raw(dtype, vec![8, 2], &bytes).unwrap()
        } else {
            Tensor::from_f32(&[8, 2], &x).unwrap()
        };
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(m.graph.clone(), m.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            let output = session.run(&[("image_features", &input)]).unwrap();
            assert_eq!(session.outputs()[0].name, "projected_features");
            assert_eq!(output[0].shape, [2, 3]);
            assert_eq!(output[0].dtype, dtype);
            let actual = if legacy {
                output[0]
                    .as_bytes()
                    .chunks_exact(2)
                    .map(|p| bf16::from_le_bytes([p[0], p[1]]).to_f32())
                    .collect()
            } else {
                output[0].to_vec_f32()
            };
            for (a, &b) in actual.into_iter().zip(&expected) {
                let tol = if legacy { 0.005 } else { 3e-5 };
                assert!(
                    (a - b).abs() <= tol,
                    "{dtype:?} {opt}: got {a}, expected {b}"
                );
            }
        }
    }
}
