use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{AstTask, ImportOptions, import_ast_checkpoint};
use serde_json::json;
use std::sync::Arc;

const PREFIX: &str = "audio_spectrogram_transformer.";

fn fixture(legacy: bool) -> Weights {
    let mut weights = Weights::new();
    let mut put = |name: &str, dims: &[usize], values: &[f32]| {
        weights.insert(
            name.into(),
            SourceTensor {
                shape: dims.into(),
                values: values.into(),
            },
        );
    };
    put("embeddings.cls_token", &[1, 1, 3], &[0., 1., 2.]);
    put("embeddings.distillation_token", &[1, 1, 3], &[1., 3., 0.]);
    put("embeddings.position_embeddings", &[1, 8, 3], &[0.; 24]);
    put(
        "embeddings.patch_embeddings.projection.weight",
        &[3, 1, 1, 1],
        &[0., 1., 0.],
    );
    put(
        "embeddings.patch_embeddings.projection.bias",
        &[3],
        &[0., 0., 1.],
    );
    let layer = if legacy {
        "encoder.layer.0"
    } else {
        "layers.0"
    };
    let (qkv, output, up, down) = if legacy {
        (
            [
                "attention.attention.query",
                "attention.attention.key",
                "attention.attention.value",
            ],
            "attention.output.dense",
            "intermediate.dense",
            "output.dense",
        )
    } else {
        (
            ["attention.q_proj", "attention.k_proj", "attention.v_proj"],
            "attention.o_proj",
            "mlp.fc1",
            "mlp.fc2",
        )
    };
    for role in qkv.into_iter().chain([output, up, down]) {
        let weight = if role == qkv[2] || role == output {
            [1., 0., 0., 0., 1., 0., 0., 0., 1.]
        } else {
            [0.; 9]
        };
        put(&format!("{layer}.{role}.weight"), &[3, 3], &weight);
    }
    for role in [output, up, down] {
        put(&format!("{layer}.{role}.bias"), &[3], &[0.; 3]);
    }
    for stem in [
        "layernorm".to_owned(),
        "classifier.layernorm".to_owned(),
        format!("{layer}.layernorm_before"),
        format!("{layer}.layernorm_after"),
    ] {
        put(&format!("{stem}.weight"), &[3], &[1.; 3]);
        put(&format!("{stem}.bias"), &[3], &[0.; 3]);
    }
    put(
        "classifier.dense.weight",
        &[2, 3],
        &[0., 1., 0., 1., 0., -1.],
    );
    put("classifier.dense.bias", &[2], &[0.25, 0.5]);
    weights
}

fn normalize(x: [f32; 3]) -> [f32; 3] {
    let mean = x.iter().sum::<f32>() / 3.;
    let var = x.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 3.;
    x.map(|x| (x - mean) / (var + 1e-4).sqrt())
}

#[test]
fn ast_preserves_patch_order_and_classifies_the_average_of_both_prefixes() {
    let cfg = json!({
        "model_type": "audio-spectrogram-transformer",
        "architectures": ["ASTForAudioClassification"], "torch_dtype": "float32",
        "hidden_size": 3, "intermediate_size": 3, "num_attention_heads": 1,
        "num_hidden_layers": 1, "qkv_bias": false, "num_labels": 2,
        "patch_size": 1, "frequency_stride": 1, "time_stride": 1,
        "max_length": 3, "num_mel_bins": 2, "layer_norm_eps": 1e-4
    });
    let input = Tensor::from_f32(&[1, 3, 2], &[1., 2., 3., 4., 5., 6.]).unwrap();
    let mask = Tensor::from_i64(&[1, 8], &[1, 1, 1, 1, 1, 0, 0, 0]).unwrap();
    let tokens = [
        [0., 1., 2.],
        [1., 3., 0.],
        [0., 1., 1.],
        [0., 3., 1.],
        [0., 5., 1.],
        [0., 2., 1.],
        [0., 4., 1.],
        [0., 6., 1.],
    ];
    let mut context = [0.; 3];
    for token in &tokens[..5] {
        for (sum, x) in context.iter_mut().zip(normalize(*token)) {
            *sum += x / 5.;
        }
    }
    let encoded = tokens.map(|token| normalize(std::array::from_fn(|i| token[i] + context[i])));
    let pooled = std::array::from_fn(|i| (encoded[0][i] + encoded[1][i]) * 0.5);
    for legacy in [false, true] {
        let root = tempfile::tempdir().unwrap();
        write_mapped_checkpoint(
            root.path(),
            &fixture(legacy),
            &cfg,
            |name| {
                Some(if name.starts_with("classifier.") {
                    name.to_owned()
                } else {
                    format!("{PREFIX}{name}")
                })
            },
            &[],
        );
        for task in [AstTask::Features, AstTask::AudioClassification] {
            let model = import_ast_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
                task,
                true,
            )
            .unwrap();
            assert_eq!(model.graph.opset_import(""), Some(29));
            assert!(
                model
                    .graph
                    .nodes()
                    .values()
                    .all(|node| node.is_default_domain())
            );
            let projection = model
                .weights
                .named_initializer(&format!(
                    "{PREFIX}embeddings.patch_embeddings.projection.weight"
                ))
                .unwrap();
            let (_, _, bytes) = model
                .weights
                .external_mmap_provenance(projection.weight())
                .unwrap();
            assert_eq!(bytes, 12);
            assert_eq!(projection.weight().dims(), [3, 1, 1, 1]);
            let mut session = InferenceSession::builder()
                .model_graph(model.graph, model.weights)
                .device(DevicePreference::Cpu)
                .build()
                .unwrap();
            let output = session
                .run(&[("input_values", &input), ("attention_mask", &mask)])
                .unwrap();
            let close = |actual: Vec<f32>, expected: &[f32]| {
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.into_iter().zip(expected) {
                    assert!((a - b).abs() < 3e-4, "{a} != {b}");
                }
            };
            if task == AstTask::Features {
                let expected: Vec<f32> = encoded.into_iter().flatten().collect();
                close(output[0].to_vec_f32(), &expected);
                close(output[1].to_vec_f32(), &pooled);
            } else {
                let row = normalize(pooled);
                close(
                    output[0].to_vec_f32(),
                    &[row[1] + 0.25, row[0] - row[2] + 0.5],
                );
            }
        }
    }
}
