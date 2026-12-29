use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, SourceTensor, Weights, gelu_exact,
    linear, norm, reference_blocks_with_layout, weights, write_mapped_checkpoint,
};
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_image_classification_checkpoint,
    import_image_feature_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

pub(super) const IMAGE: usize = 4;
pub(super) const PATCH: usize = 2;
pub(super) const CHANNELS: usize = 3;
pub(super) const POSITIONS: usize = 5;
pub(super) const LABELS: usize = 3;

pub(super) fn fixture(qkv_bias: bool) -> Weights {
    let mut w = weights();
    w.retain(|name, _| name.starts_with("encoder.layer."));
    if !qkv_bias {
        for (name, tensor) in &mut w {
            if name.contains(".attention.self.") && name.ends_with(".bias") {
                tensor.values.fill(0.);
            }
        }
    }
    for (name, shape, seed) in [
        ("patch.weight", &[HIDDEN, CHANNELS, PATCH, PATCH][..], 3),
        ("patch.bias", &[HIDDEN][..], 4),
        ("cls", &[1, 1, HIDDEN][..], 5),
        ("positions", &[1, POSITIONS, HIDDEN][..], 6),
        ("final_norm.weight", &[HIDDEN][..], 7),
        ("final_norm.bias", &[HIDDEN][..], 8),
        ("classifier.weight", &[LABELS, HIDDEN][..], 9),
        ("classifier.bias", &[LABELS][..], 10),
    ] {
        let values = (0..shape.iter().product())
            .map(|i| {
                ((i * 13 + seed * 5) % 29) as f32 * 0.045 - 0.6
                    + if name == "final_norm.weight" { 1. } else { 0. }
            })
            .collect();
        w.insert(
            name.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    }
    w
}

fn source_name(name: &str, current: bool, qkv_bias: bool) -> Option<String> {
    match name {
        "patch.weight" => Some("vit.embeddings.patch_embeddings.projection.weight".into()),
        "patch.bias" => Some("vit.embeddings.patch_embeddings.projection.bias".into()),
        "cls" => Some("vit.embeddings.cls_token".into()),
        "positions" => Some("vit.embeddings.position_embeddings".into()),
        "final_norm.weight" => Some("vit.layernorm.weight".into()),
        "final_norm.bias" => Some("vit.layernorm.bias".into()),
        name if name.starts_with("classifier.") => Some(name.into()),
        name => {
            if !qkv_bias && name.contains(".attention.self.") && name.ends_with(".bias") {
                return None;
            }
            let name = name
                .replace(".attention.output.LayerNorm.", ".layernorm_before.")
                .replace(".output.LayerNorm.", ".layernorm_after.");
            let name = if current {
                name.replace("encoder.layer.", "layers.")
                    .replace(".attention.self.query.", ".attention.q_proj.")
                    .replace(".attention.self.key.", ".attention.k_proj.")
                    .replace(".attention.self.value.", ".attention.v_proj.")
                    .replace(".attention.output.dense.", ".attention.o_proj.")
                    .replace(".intermediate.dense.", ".mlp.fc1.")
                    .replace(".output.dense.", ".mlp.fc2.")
            } else {
                name.replace(".attention.self.", ".attention.attention.")
            };
            Some(format!("vit.{name}"))
        }
    }
}

pub(super) fn reference_tokens(w: &Weights, pixels: &[f32]) -> Vec<Vec<f32>> {
    let positions = &w["positions"].values;
    let mut rows = Vec::new();
    if let Some(cls) = w.get("cls") {
        rows.push(
            cls.values
                .iter()
                .zip(positions)
                .map(|(a, b)| a + b)
                .collect(),
        );
    }
    if let Some(distill) = w.get("distillation") {
        let offset = rows.len() * HIDDEN;
        rows.push(
            distill
                .values
                .iter()
                .zip(&positions[offset..offset + HIDDEN])
                .map(|(a, b)| a + b)
                .collect(),
        );
    }
    let positioned_prefix = rows.len();
    if let Some(registers) = w.get("registers") {
        rows.extend(
            registers
                .values
                .chunks_exact(HIDDEN)
                .map(|row| row.to_vec()),
        );
    }
    for y in 0..IMAGE / PATCH {
        for x in 0..IMAGE / PATCH {
            let mut patch = Vec::new();
            for channel in 0..CHANNELS {
                for dy in 0..PATCH {
                    for dx in 0..PATCH {
                        patch.push(
                            pixels[(channel * IMAGE + y * PATCH + dy) * IMAGE + x * PATCH + dx],
                        );
                    }
                }
            }
            let start = (positioned_prefix + y * (IMAGE / PATCH) + x) * HIDDEN;
            let row = linear(w, "patch", &patch)
                .into_iter()
                .zip(&positions[start..start + HIDDEN])
                .map(|(a, b)| a + b)
                .collect();
            rows.push(row);
        }
    }
    let keep = vec![1; rows.len()];
    let rows = reference_blocks_with_layout(
        w,
        rows,
        &keep,
        EPSILON,
        0..LAYERS,
        (gelu_exact, |_, _, _| 0.),
        true,
    );
    rows.iter()
        .map(|x| norm(w, "final_norm", x, EPSILON))
        .collect()
}

#[test]
fn vit_preserves_patch_coordinates_and_classifies_the_final_cls_token() {
    let shape = [1, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| ((i * 11) % 31) as f32 * 0.08 - 0.9)
        .collect();
    for (current, msn) in [(false, false), (true, false), (true, true)] {
        let root = tempfile::tempdir().unwrap();
        let weights = fixture(!current);
        let mut cfg = json!({
            "model_type":"vit", "architectures":["ViTForImageClassification"], "image_size":IMAGE,
            "patch_size":PATCH, "num_channels":CHANNELS, "hidden_size":HIDDEN, "num_hidden_layers":LAYERS,
            "num_attention_heads":HEADS, "intermediate_size":INTERMEDIATE, "qkv_bias":!current,
            "layer_norm_eps":EPSILON, "hidden_act":"gelu", "dtype":"float32",
            "id2label":{"0":"crane","1":"crane","2":"other"}, "label2id":{"crane":1,"other":2},
        });
        if msn {
            cfg["model_type"] = json!("vit_msn");
            cfg["architectures"] = json!(["ViTMSNForImageClassification"]);
        }
        if current {
            cfg["image_size"] = json!([IMAGE, IMAGE]);
            cfg["patch_size"] = json!([PATCH, PATCH]);
        }

        write_mapped_checkpoint(
            root.path(),
            &weights,
            &cfg,
            |name| source_name(name, current, !current),
            &[],
        );
        let imported = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(imported.pixel_dimensions, Some((IMAGE, IMAGE)));
        assert_eq!(imported.num_labels, LABELS);
        assert_eq!(imported.graph.opset_import(""), Some(29));
        // A class-only head has no consumer for a patch-only observation.
        for node in imported
            .graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Slice")
        {
            for id in node.output_values() {
                assert!(
                    imported.graph.outputs().contains(&id)
                        || !imported.graph.consumers(id).is_empty()
                );
            }
        }
        let features = import_image_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(
            features.layout,
            ImageFeatureLayout::Tokens {
                sequence_length: POSITIONS,
                hidden_size: HIDDEN
            }
        );
        assert!(
            features
                .weights
                .named_initializer("classifier.weight")
                .is_none()
        );
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        for (name, tensor) in &weights {
            let Some(name) = source_name(name, current, !current) else {
                continue;
            };
            let bound = imported.weights.named_initializer(&name).unwrap();
            assert_eq!(bound.weight().dims(), tensor.shape);
            assert_eq!(
                imported.weights.bytes(bound.weight()).unwrap(),
                tensor
                    .values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            assert!(
                imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .is_some()
            );
        }
        let expected = linear(
            &weights,
            "classifier",
            &reference_tokens(&weights, &pixels)[0],
        );
        let input = Tensor::from_f32(&shape, &pixels).unwrap();
        for opt in ["none", "all"] {
            let mut runtime = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .execution_provider(crate::cpu_for_test(opt))
                .build()
                .unwrap();
            assert_eq!(runtime.outputs()[0].name, "logits");
            let out = runtime.run(&[("pixel_values", &input)]).unwrap();
            let [logits] = out.as_slice() else {
                panic!("expected one ViT output")
            };
            assert_eq!(logits.shape, [1, LABELS]);
            for (i, (&a, &b)) in logits.to_vec_f32().iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 5e-4,
                    "{opt} classifier[{i}]: Native={a} scalar={b}"
                );
            }
        }
        if !current {
            let invalid = tempfile::tempdir().unwrap();
            cfg["image_size"] = json!([IMAGE, IMAGE + PATCH]);
            write_mapped_checkpoint(
                invalid.path(),
                &weights,
                &cfg,
                |n| source_name(n, current, !current),
                &[],
            );
            let error = import_image_classification_checkpoint(
                invalid.path(),
                Arc::new(Admission),
                ImportOptions::default(),
            )
            .err()
            .expect("fixed square-image profile must reject a rectangular input declaration");
            assert!(format!("{error:#}").contains("is not square"));
        }
    }
}

#[test]
fn ijepa_returns_only_raster_tokens_and_classifies_their_final_mean() {
    let root = tempfile::tempdir().unwrap();
    let bare = tempfile::tempdir().unwrap();
    let mut weights = fixture(true);
    weights.remove("cls");
    let positions = weights.get_mut("positions").unwrap();
    positions.shape[1] -= 1;
    positions.values.drain(..HIDDEN);
    let mut cfg = json!({
        "model_type":"ijepa", "architectures":["IJepaForImageClassification"], "image_size":IMAGE,
        "patch_size":PATCH, "num_channels":CHANNELS, "hidden_size":HIDDEN, "num_hidden_layers":LAYERS,
        "num_attention_heads":HEADS, "intermediate_size":INTERMEDIATE, "layer_norm_eps":EPSILON,
        "mlp_ratio": INTERMEDIATE as f64 / HIDDEN as f64, "num_labels":LABELS, "torch_dtype":"float32",
    });
    let names = |n: &str, current: bool| source_name(n, current, true).unwrap();
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &cfg,
        |n| Some(names(n, true).replacen("vit.", "ijepa.", 1)),
        &[],
    );
    cfg["architectures"] = json!(["IJepaModel"]);
    write_mapped_checkpoint(
        bare.path(),
        &weights,
        &cfg,
        |n| {
            (!n.starts_with("classifier.")).then(|| {
                let name = names(n, false);
                name.strip_prefix("vit.").unwrap().to_owned()
            })
        },
        &[],
    );

    let logits = import_image_classification_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let features =
        import_image_feature_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let base =
        import_image_feature_checkpoint(bare.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let layout = ImageFeatureLayout::Tokens {
        sequence_length: POSITIONS - 1,
        hidden_size: HIDDEN,
    };
    assert_eq!(features.layout, layout);
    assert_eq!(base.layout, layout);
    assert_eq!(features.pixel_dimensions, Some((IMAGE, IMAGE)));
    assert!(
        features
            .weights
            .named_initializer("classifier.weight")
            .is_none()
    );
    for (name, tensor) in &weights {
        let name = names(name, true).replacen("vit.", "ijepa.", 1);
        let bound = logits.weights.named_initializer(&name).unwrap();
        assert_eq!(bound.weight().dims(), tensor.shape);
        assert_eq!(
            logits.weights.bytes(bound.weight()).unwrap(),
            tensor
                .values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert!(
            logits
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
    }
    let shape = [1, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| (i * 13 % 29) as f32 * 0.091 - 0.83)
        .collect();
    let input = Tensor::from_f32(&shape, &pixels).unwrap();
    let tokens = reference_tokens(&weights, &pixels);
    let pooled: Vec<_> = (0..HIDDEN)
        .map(|i| tokens.iter().map(|row| row[i]).sum::<f32>() / tokens.len() as f32)
        .collect();
    let expected_logits = linear(&weights, "classifier", &pooled);
    let expected_features: Vec<_> = tokens.into_iter().flatten().collect();
    for opt in ["none", "all"] {
        for (graph, weights, name, shape, expected) in [
            (
                &logits.graph,
                &logits.weights,
                "logits",
                vec![1, LABELS],
                &expected_logits,
            ),
            (
                &features.graph,
                &features.weights,
                "hidden_states",
                vec![1, POSITIONS - 1, HIDDEN],
                &expected_features,
            ),
            (
                &base.graph,
                &base.weights,
                "hidden_states",
                vec![1, POSITIONS - 1, HIDDEN],
                &expected_features,
            ),
        ] {
            assert_eq!(graph.opset_import(""), Some(29));
            assert!(graph.nodes().values().all(|n| n.is_default_domain()));
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), weights.clone())
                .execution_provider(crate::cpu_for_test(opt))
                .build()
                .unwrap();
            assert_eq!(session.outputs()[0].name, name);
            let output = session.run(&[("pixel_values", &input)]).unwrap();
            assert_eq!(output[0].shape, shape);
            let actual = output[0].to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (a - b).abs() < 5e-4,
                    "{opt}, {name}[{i}]: Native={a} scalar={b}"
                );
            }
        }
    }
}

#[test]
fn deit_keeps_both_positioned_prefix_rows_and_averages_distinct_teacher_heads() {
    let shape = [1, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| ((i * 17 + 3) % 31) as f32 * 0.075 - 0.91)
        .collect();
    let input = Tensor::from_f32(&shape, &pixels).unwrap();
    for teacher in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut weights = fixture(true);
        let extra_row: Vec<_> = (0..HIDDEN)
            .map(|i| (i * 7 % 13) as f32 * 0.28 - 1.4)
            .collect();
        let positions = weights.get_mut("positions").unwrap();
        positions.shape[1] += 1;
        positions.values.splice(HIDDEN..HIDDEN, extra_row);
        weights.insert(
            "distillation".into(),
            SourceTensor {
                shape: vec![1, 1, HIDDEN],
                values: (0..HIDDEN)
                    .map(|i| (i * 11 % 19) as f32 * 0.17 - 1.6)
                    .collect(),
            },
        );
        if teacher {
            weights.insert(
                "distill_head.weight".into(),
                SourceTensor {
                    shape: vec![LABELS, HIDDEN],
                    values: (0..LABELS * HIDDEN)
                        .map(|i| (i * 13 % 29) as f32 * 0.11 - 1.3)
                        .collect(),
                },
            );
            weights.insert(
                "distill_head.bias".into(),
                SourceTensor {
                    shape: vec![LABELS],
                    values: (0..LABELS).map(|i| 0.31 + i as f32 * 0.28).collect(),
                },
            );
        }
        let architecture = if teacher {
            "DeiTForImageClassificationWithTeacher"
        } else {
            "DeiTForImageClassification"
        };
        let cfg = json!({
            "model_type":"deit", "architectures":[architecture], "image_size":IMAGE,
            "patch_size":PATCH, "num_channels":CHANNELS, "hidden_size":HIDDEN, "num_hidden_layers":LAYERS,
            "num_attention_heads":HEADS, "intermediate_size":INTERMEDIATE, "layer_norm_eps":EPSILON,
            "num_labels":LABELS, "torch_dtype":"float32",
        });
        let key = |n: &str| {
            if n == "distillation" {
                "deit.embeddings.distillation_token".into()
            } else if let Some(role) = n.strip_prefix("distill_head.") {
                format!("distillation_classifier.{role}")
            } else if teacher && n.starts_with("classifier.") {
                format!("cls_{n}")
            } else {
                source_name(n, !teacher, true)
                    .unwrap()
                    .replacen("vit.", "deit.", 1)
            }
        };
        write_mapped_checkpoint(root.path(), &weights, &cfg, |n| Some(key(n)), &[]);
        let logits = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let features = import_image_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(
            features.layout,
            ImageFeatureLayout::Tokens {
                sequence_length: POSITIONS + 1,
                hidden_size: HIDDEN
            }
        );
        assert_eq!(logits.num_labels, LABELS);
        for graph in [&logits.graph, &features.graph] {
            assert_eq!(graph.opset_import(""), Some(29));
            assert!(graph.nodes().values().all(|n| n.is_default_domain()));
        }
        for (role, source) in &weights {
            let name = key(role);
            let bound = logits.weights.named_initializer(&name).unwrap();
            assert_eq!(bound.weight().dims(), source.shape);
            assert_eq!(
                logits.weights.bytes(bound.weight()).unwrap(),
                source
                    .values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            assert!(
                logits
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .is_some()
            );
            if role.starts_with("classifier.") || role.starts_with("distill_head.") {
                assert!(features.weights.named_initializer(&name).is_none());
            }
        }
        let tokens = reference_tokens(&weights, &pixels);
        let mut expected = linear(&weights, "classifier", &tokens[0]);
        if teacher {
            let secondary = linear(&weights, "distill_head", &tokens[1]);
            for (a, b) in expected.iter_mut().zip(secondary) {
                *a = (*a + b) / 2.;
            }
        }
        let expected_features: Vec<_> = tokens.into_iter().flatten().collect();
        for opt in ["none", "all"] {
            for (graph, weights, output, shape, expected) in [
                (
                    logits.graph.clone(),
                    logits.weights.clone(),
                    "logits",
                    vec![1, LABELS],
                    &expected,
                ),
                (
                    features.graph.clone(),
                    features.weights.clone(),
                    "hidden_states",
                    vec![1, POSITIONS + 1, HIDDEN],
                    &expected_features,
                ),
            ] {
                let mut session = InferenceSession::builder()
                    .model_graph(graph, weights)
                    .execution_provider(crate::cpu_for_test(opt))
                    .build()
                    .unwrap();
                assert_eq!(session.outputs()[0].name, output);
                let out = session.run(&[("pixel_values", &input)]).unwrap();
                assert_eq!(out[0].shape, shape);
                let actual = out[0].to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{opt}, teacher={teacher}, {output}[{i}]: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn vit_and_vit_msn_features_return_cls_and_raster_rows_without_pooling() {
    let shape = [1, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| ((i * 13 + 3) % 31) as f32 * 0.06 - 0.7)
        .collect();
    let input = Tensor::from_f32(&shape, &pixels).unwrap();
    for msn in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut weights = fixture(true);
        weights.retain(|name, _| !name.starts_with("classifier."));
        let extras: &[(&str, &[usize], &[f32])] = if msn {
            &[("vit.embeddings.mask_token", &[1, 1, HIDDEN], &[0.5; HIDDEN])]
        } else {
            &[
                (
                    "pooler.dense.weight",
                    &[HIDDEN, HIDDEN],
                    &[0.4; HIDDEN * HIDDEN],
                ),
                ("pooler.dense.bias", &[HIDDEN], &[0.2; HIDDEN]),
            ]
        };
        let names = |name: &str| {
            source_name(name, msn, true).map(|name| {
                if msn {
                    name
                } else {
                    name.strip_prefix("vit.").unwrap().into()
                }
            })
        };
        let cfg = json!({
            "model_type":if msn {"vit_msn"} else {"vit"},
            "architectures":[if msn {"ViTMSNModel"} else {"ViTModel"}],
            "image_size":IMAGE, "patch_size":PATCH, "num_channels":CHANNELS, "hidden_size":HIDDEN,
            "num_hidden_layers":LAYERS, "num_attention_heads":HEADS, "intermediate_size":INTERMEDIATE,
            "qkv_bias":true, "layer_norm_eps":EPSILON, "hidden_act":"gelu", "dtype":"float32",
        });
        write_mapped_checkpoint(root.path(), &weights, &cfg, names, extras);
        let imported = import_image_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        assert_eq!(
            imported.layout,
            ImageFeatureLayout::Tokens {
                sequence_length: POSITIONS,
                hidden_size: HIDDEN
            }
        );
        for &(name, _, _) in extras {
            assert!(imported.weights.named_initializer(name).is_none());
        }
        for (name, tensor) in &weights {
            let name = names(name).unwrap();
            let bound = imported.weights.named_initializer(&name).unwrap();
            assert_eq!(bound.weight().dims(), tensor.shape);
            assert_eq!(
                imported.weights.bytes(bound.weight()).unwrap(),
                tensor
                    .values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            assert!(
                imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .is_some()
            );
        }
        let expected: Vec<_> = reference_tokens(&weights, &pixels)
            .into_iter()
            .flatten()
            .collect();
        for opt in ["none", "all"] {
            let mut runtime = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .execution_provider(crate::cpu_for_test(opt))
                .build()
                .unwrap();
            assert_eq!(runtime.outputs()[0].name, "hidden_states");
            let out = runtime.run(&[("pixel_values", &input)]).unwrap();
            let [features] = out.as_slice() else {
                panic!("expected full ViT token sequence")
            };
            assert_eq!(features.shape, [1, POSITIONS, HIDDEN]);
            let values = features.to_vec_f32();
            assert_eq!(values.len(), expected.len());
            for (i, (&a, &b)) in values.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 5e-4,
                    "{opt} feature[{i}]: Native={a} scalar={b}"
                );
            }
        }
    }
}
