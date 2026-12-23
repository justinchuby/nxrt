use super::{Admission, SourceTensor, Weights, clip_text, linear, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_checkpoint, import_siglip_text_checkpoint};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const HIDDEN: usize = 6;

pub(super) fn config(paired: bool) -> Value {
    let text = json!({
        "model_type": "siglip_text_model",
        "vocab_size": 12, "max_position_embeddings": 7, "hidden_size": HIDDEN,
        "num_attention_heads": 2, "intermediate_size": 8, "num_hidden_layers": 1,
        "layer_norm_eps": 1e-5, "eos_token_id": 5, "pad_token_id": 0
    });
    if paired {
        json!({
            "model_type":"siglip", "architectures":["SiglipModel"], "text_config":text,
            "vision_config":{"model_type":"siglip_vision_model"}, "torch_dtype":"float32"
        })
    } else {
        let mut text = text;
        text["architectures"] = json!(["SiglipTextModel"]);
        text["dtype"] = json!("float32");
        text["projection_size"] = json!(4);
        text
    }
}

pub(super) fn fixture(width: usize) -> Weights {
    let mut weights = clip_text::fixture(false);
    for (name, shape, step) in [
        ("head.weight", vec![width, HIDDEN], 0.083),
        ("head.bias", vec![width], 0.051),
    ] {
        let values = (0..shape.iter().product())
            .map(|i| ((i * 13 + 19) % 31) as f32 * step - 0.6)
            .collect();
        weights.insert(name.into(), SourceTensor { shape, values });
    }
    weights
}

fn write(root: &Path, weights: &Weights, config: &Value, paired: bool) {
    let extras: &[(&str, &[usize], &[f32])] = if paired {
        &[
            ("logit_scale", &[1], &[1.7]),
            ("logit_bias", &[1], &[-0.2]),
            ("vision_model.embeddings.patch_embedding.bias", &[1], &[0.3]),
        ]
    } else {
        &[]
    };
    write_mapped_checkpoint(
        root,
        weights,
        config,
        |name| {
            Some(if paired {
                format!("text_model.{name}")
            } else {
                name.into()
            })
        },
        extras,
    );
}

fn siglip2_config(paired: bool) -> Value {
    let mut config = config(paired);
    if paired {
        config["model_type"] = json!("siglip2");
        config["architectures"] = json!(["Siglip2Model"]);
        config["text_config"]["model_type"] = json!("siglip2_text_model");
        config["vision_config"] = json!({"model_type":"siglip2_vision_model", "num_patches": 256});
    } else {
        config["model_type"] = json!("siglip2_text_model");
        config["architectures"] = json!(["Siglip2TextModel"]);
    }
    config
}

#[test]
fn siglip_text_is_bidirectional_and_projects_the_last_row_even_if_masked() {
    let ids = [[9, 3, 5, 0, 0], [1, 5, 9, 3, 8]];
    let keep = [[1, 1, 1, 0, 0], [1, 0, 1, 1, 1]];
    let activation = |x: f32| 0.5 * x * (1. + (0.797_884_6 * (x + 0.044715 * x.powi(3))).tanh());
    for (config, paired, width) in [
        (config(false), false, 4),
        (config(true), true, HIDDEN),
        (siglip2_config(false), false, 4),
        (siglip2_config(true), true, HIDDEN),
    ] {
        let root = tempfile::tempdir().unwrap();
        let weights = fixture(width);
        write(root.path(), &weights, &config, paired);
        let imported = import_siglip_text_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(
            (
                imported.vocab_size,
                imported.max_sequence_length,
                imported.projected_width
            ),
            (12, 7, width)
        );
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        assert!(imported.weights.named_initializer("logit_scale").is_none());
        let file = fs::read(root.path().join("model.safetensors")).unwrap();
        let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..start]).unwrap();
        for role in ["head.weight", "head.bias"] {
            let key = if paired {
                format!("text_model.{role}")
            } else {
                role.into()
            };
            let bound = imported.weights.named_initializer(&key).unwrap();
            let (_, offset, len) = imported
                .weights
                .external_mmap_provenance(bound.weight())
                .unwrap();
            let bytes = header[key]["data_offsets"].as_array().unwrap();
            let from = start + bytes[0].as_u64().unwrap() as usize;
            let to = start + bytes[1].as_u64().unwrap() as usize;
            assert_eq!((offset, len), (from, to - from));
            assert_eq!(
                imported.weights.bytes(bound.weight()).unwrap(),
                &file[from..to]
            );
        }
        let rows: Vec<_> = ids
            .iter()
            .zip(keep)
            .map(|(ids, keep)| {
                clip_text::reference_with_attention(&weights, ids, &keep, false, activation)
            })
            .collect();
        let expected_hidden: Vec<_> = rows.iter().flatten().flatten().copied().collect();
        let expected_pooled: Vec<_> = rows
            .iter()
            .flat_map(|x| linear(&weights, "head", x.last().unwrap()))
            .collect();
        let ids = Tensor::from_i64(&[2, 5], ids.as_flattened()).unwrap();
        let keep = Tensor::from_i64(&[2, 5], keep.as_flattened()).unwrap();
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            assert_eq!(
                session
                    .outputs()
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect::<Vec<_>>(),
                ["last_hidden_state", "pooler_output"]
            );
            let output = session
                .run(&[("input_ids", &ids), ("attention_mask", &keep)])
                .unwrap();
            assert_eq!(output[0].shape, [2, 5, HIDDEN]);
            assert_eq!(output[1].shape, [2, width]);
            for (tensor, expected) in output.iter().zip([&expected_hidden, &expected_pooled]) {
                let values = tensor.to_vec_f32();
                assert_eq!(values.len(), expected.len());
                for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 7e-5,
                        "{} {opt} [{i}]: Native={a} scalar={b}",
                        config["model_type"]
                    );
                }
            }
        }
    }
}

#[test]
fn siglip_text_requires_the_original_projection_bias() {
    let root = tempfile::tempdir().unwrap();
    let mut weights = fixture(4);
    weights.remove("head.bias").unwrap();
    write(root.path(), &weights, &config(false), false);
    let Err(err) =
        import_siglip_text_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("SigLIP text must not replace its learned head bias");
    };
    assert!(format!("{err:#}").contains("head.bias"), "{err:#}");
}

#[test]
fn siglip2_requires_its_matching_text_config_not_a_mixed_family() {
    let root = tempfile::tempdir().unwrap();
    let mut config = siglip2_config(true);
    config["text_config"]["model_type"] = json!("siglip_text_model");
    fs::write(root.path().join("config.json"), config.to_string()).unwrap();
    let Err(err) =
        import_siglip_text_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("paired SigLIP2 must not silently consume a SigLIP text config");
    };
    assert!(
        format!("{err:#}").contains("requires Siglip2TextModel"),
        "{err:#}"
    );
}

#[test]
fn siglip2_registry_distinguishes_standalone_text_and_paired_retrieval() {
    let root = tempfile::tempdir().unwrap();
    for paired in [true, false] {
        fs::write(
            root.path().join("config.json"),
            siglip2_config(paired).to_string(),
        )
        .unwrap();
        let Err(err) =
            import_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        else {
            panic!("SigLIP2 text must not be dispatched as a causal decoder");
        };
        let route = if paired {
            "use import_siglip_checkpoint"
        } else {
            "use import_siglip_text_checkpoint"
        };
        assert!(format!("{err:#}").contains(route), "{err:#}");
    }
}
