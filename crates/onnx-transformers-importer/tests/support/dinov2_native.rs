use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, SourceTensor, linear,
    vit::{CHANNELS, IMAGE, LABELS, PATCH, POSITIONS, fixture, reference_tokens},
    write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_image_classification_checkpoint,
    import_image_feature_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

fn source_name(name: &str, classifier: bool, with_registers: bool) -> Option<String> {
    let prefix = match (classifier, with_registers) {
        (true, true) => "dinov2_with_registers.",
        (true, false) => "dinov2.",
        (false, _) => "",
    };
    let mapped = match name {
        "patch.weight" => "embeddings.patch_embeddings.projection.weight".into(),
        "patch.bias" => "embeddings.patch_embeddings.projection.bias".into(),
        "cls" => "embeddings.cls_token".into(),
        "positions" => "embeddings.position_embeddings".into(),
        "mask" => "embeddings.mask_token".into(),
        "registers" => "embeddings.register_tokens".into(),
        "final_norm.weight" => "layernorm.weight".into(),
        "final_norm.bias" => "layernorm.bias".into(),
        n if n.starts_with("classifier.") => return classifier.then(|| n.into()),
        n => {
            let n = n
                .replace(".attention.output.LayerNorm.", ".norm1.")
                .replace(".output.LayerNorm.", ".norm2.")
                .replace(".intermediate.dense.", ".mlp.fc1.")
                .replace(".output.dense.", ".mlp.fc2.")
                .replace(".attention.mlp.fc2.", ".attention.output.dense.")
                .replace(".ls1", ".layer_scale1.lambda1")
                .replace(".ls2", ".layer_scale2.lambda1");
            if classifier {
                n.replace(".attention.self.", ".attention.attention.")
            } else {
                n.replace(".attention.self.query.", ".attention.q_proj.")
                    .replace(".attention.self.key.", ".attention.k_proj.")
                    .replace(".attention.self.value.", ".attention.v_proj.")
                    .replace(".attention.output.dense.", ".attention.o_proj.")
            }
        }
    };
    Some(format!("{prefix}{mapped}"))
}

#[test]
fn dinov2_keeps_layer_scales_and_classifies_cls_plus_mean_patches() {
    check_dinov2(false);
}

#[test]
fn dinov2_registers_are_unpositioned_features_but_not_patch_pool_members() {
    check_dinov2(true);
}

fn check_dinov2(with_registers: bool) {
    let shape = [1, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| ((i * 13 + 7) % 31) as f32 * 0.06 - 0.7)
        .collect();
    let input = Tensor::from_f32(&shape, &pixels).unwrap();
    let mut weights = fixture(true);
    let registers = if with_registers { 2 } else { 0 };
    if with_registers {
        weights.insert(
            "registers".into(),
            SourceTensor {
                shape: vec![1, registers, HIDDEN],
                values: (0..registers * HIDDEN)
                    .map(|i| (i as f32 - 2.) * 0.41)
                    .collect(),
            },
        );
    }
    for (name, shape, seed) in [
        ("mask", &[1, HIDDEN][..], 5),
        ("classifier.weight", &[LABELS, HIDDEN * 2][..], 7),
    ] {
        let values = (0..shape.iter().product())
            .map(|i| ((i * 11 + seed) % 23) as f32 * 0.065 - 0.6)
            .collect();
        weights.insert(
            name.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    }
    for i in 0..LAYERS {
        for (role, factor) in [("ls1", 0.3), ("ls2", 0.65)] {
            weights.insert(
                format!("encoder.layer.{i}.{role}"),
                SourceTensor {
                    shape: vec![HIDDEN],
                    values: (0..HIDDEN)
                        .map(|d| factor + i as f32 * 0.1 - d as f32 * 0.2)
                        .collect(),
                },
            );
        }
    }
    let tokens = reference_tokens(&weights, &pixels);
    let mut pooled = tokens[0].clone();
    pooled.extend((0..HIDDEN).map(|d| {
        tokens[1 + registers..].iter().map(|r| r[d]).sum::<f32>() / (POSITIONS - 1) as f32
    }));
    let logits = linear(&weights, "classifier", &pooled);
    let features: Vec<_> = tokens.into_iter().flatten().collect();
    for classifier in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let (model, class) = match (with_registers, classifier) {
            (true, true) => (
                "dinov2_with_registers",
                "Dinov2WithRegistersForImageClassification",
            ),
            (true, false) => ("dinov2_with_registers", "Dinov2WithRegistersModel"),
            (false, true) => ("dinov2", "Dinov2ForImageClassification"),
            (false, false) => ("dinov2", "Dinov2Model"),
        };
        let mut cfg = json!({
            "model_type":model, "architectures":[class],
            "image_size":IMAGE, "patch_size":PATCH, "num_channels":CHANNELS, "hidden_size":HIDDEN,
            "num_hidden_layers":LAYERS, "num_attention_heads":HEADS, "mlp_ratio":INTERMEDIATE as f64 / HIDDEN as f64,
            "qkv_bias":true, "layerscale_value":1.0, "layer_norm_eps":EPSILON,
            "hidden_act":"gelu", "use_mask_token":true, "use_swiglu_ffn":false,
            "dtype":"float32", "num_labels":LABELS,
        });
        if with_registers {
            cfg["num_register_tokens"] = json!(registers);
            cfg["interpolate_antialias"] = json!(true);
            cfg["interpolate_offset"] = json!(0.);
            cfg["out_features"] = json!(["stage2"]);
            cfg["out_indices"] = json!([2]);
        }
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &cfg,
            |name| source_name(name, classifier, with_registers),
            &[],
        );
        let feature = import_image_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(feature.pixel_dimensions, Some((IMAGE, IMAGE)));
        assert_eq!(
            feature.layout,
            ImageFeatureLayout::Tokens {
                sequence_length: POSITIONS + registers,
                hidden_size: HIDDEN
            }
        );
        let mut cases = vec![(
            feature.graph,
            feature.weights,
            "hidden_states",
            vec![1, POSITIONS + registers, HIDDEN],
            &features,
        )];
        if classifier {
            let model = import_image_classification_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
            )
            .unwrap_or_else(|error| panic!("{error:#}"));
            assert_eq!(model.num_labels, LABELS);
            cases.push((
                model.graph,
                model.weights,
                "logits",
                vec![1, LABELS],
                &logits,
            ));
        }
        for (graph, mapped, name, output_shape, expected) in cases {
            assert_eq!(graph.opset_import(""), Some(29));
            assert!(graph.nodes().values().all(|n| n.is_default_domain()));
            for (key, tensor) in &weights {
                let Some(key) = source_name(key, classifier, with_registers) else {
                    continue;
                };
                let bound = mapped.named_initializer(&key);
                if key.ends_with("mask_token")
                    || (name == "hidden_states" && key.starts_with("classifier."))
                {
                    assert!(bound.is_none());
                    continue;
                }
                let bound = bound.unwrap_or_else(|| panic!("missing mapped tensor {key}"));
                assert_eq!(bound.weight().dims(), tensor.shape);
                assert_eq!(
                    mapped.bytes(bound.weight()).unwrap(),
                    tensor
                        .values
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<_>>()
                );
                assert!(mapped.external_mmap_provenance(bound.weight()).is_some());
            }
            for opt in ["none", "all"] {
                let mut runtime = InferenceSession::builder()
                    .model_graph(graph.clone(), mapped.clone())
                    .device(DevicePreference::Cpu)
                    .option("optimization", opt)
                    .build()
                    .unwrap();
                assert_eq!(runtime.outputs()[0].name, name);
                let outputs = runtime.run(&[("pixel_values", &input)]).unwrap();
                let [output] = outputs.as_slice() else {
                    panic!("expected exactly one DINOv2 output")
                };
                assert_eq!(output.shape, output_shape);
                let actual = output.to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{name}[{i}] ({opt}): Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}
