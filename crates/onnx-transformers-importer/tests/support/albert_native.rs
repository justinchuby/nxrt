use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, POSITIONS, SourceTensor, VOCAB, Weights, add,
    linear, norm, reference_blocks, tanh_gelu, weights, write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, ImportedEncoderCheckpoint, import_albert_pretraining_checkpoint,
    import_encoder_checkpoint, import_masked_lm_checkpoint,
    import_sequence_classification_checkpoint, import_token_classification_checkpoint,
};
use serde_json::{Value, json};
use std::sync::Arc;

pub(super) const EMBED: usize = 3;
const PROJECTION: &str = "encoder.embedding_hidden_mapping_in";

pub(super) fn albert_weights() -> Weights {
    let mut w = weights();
    for (name, tensor) in &mut w {
        if name.starts_with("embeddings.") {
            *tensor.shape.last_mut().unwrap() = EMBED;
            tensor.values = tensor
                .values
                .chunks_exact(HIDDEN)
                .flat_map(|row| row[..EMBED].iter().copied())
                .collect();
        }
    }
    for (name, shape, seed) in [
        (
            "encoder.embedding_hidden_mapping_in.weight",
            &[HIDDEN, EMBED][..],
            1,
        ),
        ("encoder.embedding_hidden_mapping_in.bias", &[HIDDEN][..], 2),
        ("predictions.dense.weight", &[EMBED, HIDDEN][..], 3),
        ("predictions.dense.bias", &[EMBED][..], 4),
        ("predictions.LayerNorm.weight", &[EMBED][..], 5),
        ("predictions.LayerNorm.bias", &[EMBED][..], 6),
        ("predictions.bias", &[VOCAB][..], 7),
    ] {
        let values = (0..shape.iter().product())
            .map(|index| ((index * 7 + seed * 3) % 17) as f32 * 0.06 - 0.4)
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

fn source_name(name: &str, inner: usize) -> String {
    if name.starts_with("predictions.") || name.starts_with("classifier.") {
        return name.into();
    }
    let Some((index, role)) = name
        .strip_prefix("encoder.layer.")
        .and_then(|s| s.split_once('.'))
    else {
        return format!("albert.{name}");
    };
    let index = index.parse::<usize>().unwrap();
    let role = role
        .replace("attention.self.", "attention.")
        .replace("attention.output.", "attention.")
        .replace("intermediate.dense.", "ffn.")
        .replace("output.dense.", "ffn_output.")
        .replace("output.LayerNorm.", "full_layer_layer_norm.");
    format!(
        "albert.encoder.albert_layer_groups.{}.albert_layers.{}.{role}",
        index / inner,
        index % inner
    )
}

fn config(class: &str, depth: usize, groups: usize, inner: usize) -> Value {
    json!({
        "model_type": "albert", "architectures": [class],
        "embedding_size": EMBED, "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": depth, "num_hidden_groups": groups, "inner_group_num": inner,
        "num_attention_heads": HEADS, "vocab_size": VOCAB, "max_position_embeddings": POSITIONS,
        "type_vocab_size": 2, "hidden_act": "gelu_new", "layer_norm_eps": EPSILON,
        "dtype": "float32", "down_scale_factor": 1, "num_memory_blocks": 0,
    })
}

pub(super) fn reference_inputs(weights: &Weights, ids: &[i64], types: &[i64]) -> Vec<Vec<f32>> {
    let row = |name: &str, i| &weights[name].values[i * EMBED..(i + 1) * EMBED];
    ids.iter()
        .enumerate()
        .map(|(i, &id)| {
            let x = add(
                &add(
                    row("embeddings.word_embeddings.weight", id as usize),
                    row("embeddings.token_type_embeddings.weight", types[i] as usize),
                ),
                row("embeddings.position_embeddings.weight", i),
            );
            linear(
                weights,
                PROJECTION,
                &norm(weights, "embeddings.LayerNorm", &x, EPSILON),
            )
        })
        .collect()
}

pub(super) fn check_native(
    imported: &ImportedEncoderCheckpoint,
    ids: &[i64],
    types: &[i64],
    keep: &[i64],
    output_shape: &[usize],
    expected: &[f32],
) {
    assert_eq!(imported.model.graph.opset_import(""), Some(29));
    assert!(
        imported
            .model
            .graph
            .nodes()
            .values()
            .all(|n| n.is_default_domain())
    );
    let shape = [1, ids.len()];
    let input_ids = Tensor::from_i64(&shape, ids).unwrap();
    let attention_mask = Tensor::from_i64(&shape, keep).unwrap();
    let token_type_ids = Tensor::from_i64(&shape, types).unwrap();
    for optimization in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(imported.model.graph.clone(), imported.weights.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", optimization)
            .build()
            .unwrap();
        let outputs = session
            .run(&[
                ("input_ids", &input_ids),
                ("attention_mask", &attention_mask),
                ("token_type_ids", &token_type_ids),
            ])
            .unwrap();
        let [output] = outputs.as_slice() else {
            panic!("expected a single encoder output")
        };
        assert_eq!(output.shape, output_shape);
        let actual = output.to_vec_f32();
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() < 4e-4,
                "{}[{i}]: Native={a} scalar={b}",
                imported.model.output_name
            );
        }
    }
}

#[test]
fn albert_pretraining_keeps_group_sharing_and_original_sentence_order_logits() {
    let ids = [2, 1, 4, 3];
    let types = [1, 0, 0, 1];
    let keep = [1, 0, 1, 1];
    let mut weights = albert_weights();
    for (role, out, seed) in [("pooler", HIDDEN, 3), ("sop_classifier.classifier", 2, 9)] {
        for (suffix, shape) in [("weight", vec![out, HIDDEN]), ("bias", vec![out])] {
            let values = (0..shape.iter().product())
                .map(|i| ((i * 13 + seed * 5) % 29) as f32 * 0.07 - 0.69)
                .collect();
            weights.insert(format!("{role}.{suffix}"), SourceTensor { shape, values });
        }
    }
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config("AlbertForPreTraining", 4, 2, 1);
    cfg["num_labels"] = json!(2);
    let source_key = |name: &str| {
        if name.starts_with("sop_classifier.") {
            name.to_owned()
        } else {
            source_name(name, 1)
        }
    };
    write_mapped_checkpoint(root.path(), &weights, &cfg, |n| Some(source_key(n)), &[]);
    let admission = Arc::new(Admission);
    let pretrain = import_albert_pretraining_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let masked =
        import_masked_lm_checkpoint(root.path(), admission.clone(), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let features = import_encoder_checkpoint(root.path(), admission, ImportOptions::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(pretrain.model.output_name, "prediction_logits");
    assert_eq!(pretrain.model.output_vocab, Some(VOCAB));
    assert_eq!(pretrain.model.graph.opset_import(""), Some(29));
    assert!(
        pretrain
            .model
            .graph
            .nodes()
            .values()
            .all(|n| n.is_default_domain())
    );
    assert!(
        pretrain
            .weights
            .named_initializer("predictions.decoder.weight")
            .is_none()
    );
    for (name, tensor) in &weights {
        let name = source_key(name);
        let bound = pretrain.weights.named_initializer(&name).unwrap();
        assert_eq!(bound.weight().dims(), tensor.shape);
        assert_eq!(
            pretrain.weights.bytes(bound.weight()).unwrap(),
            tensor
                .values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert!(
            pretrain
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
        if name.starts_with("sop_classifier.") || name.starts_with("albert.pooler.") {
            assert!(masked.weights.named_initializer(&name).is_none());
            assert!(features.weights.named_initializer(&name).is_none());
        }
    }

    let hidden = reference_blocks(
        &weights,
        reference_inputs(&weights, &ids, &types),
        &keep,
        EPSILON,
        tanh_gelu,
        [0, 0, 1, 1],
    );
    let prediction: Vec<_> = hidden
        .iter()
        .flat_map(|x| {
            let transformed: Vec<_> = linear(&weights, "predictions.dense", x)
                .into_iter()
                .map(tanh_gelu)
                .collect();
            let x = norm(&weights, "predictions.LayerNorm", &transformed, EPSILON);
            weights["embeddings.word_embeddings.weight"]
                .values
                .chunks_exact(EMBED)
                .zip(&weights["predictions.bias"].values)
                .map(|(row, bias)| row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() + bias)
                .collect::<Vec<_>>()
        })
        .collect();
    let pooled: Vec<_> = linear(&weights, "pooler", &hidden[0])
        .into_iter()
        .map(f32::tanh)
        .collect();
    let sop = linear(&weights, "sop_classifier.classifier", &pooled);
    let shape = [1, ids.len()];
    let input_ids = Tensor::from_i64(&shape, &ids).unwrap();
    let token_types = Tensor::from_i64(&shape, &types).unwrap();
    let attention_mask = Tensor::from_i64(&shape, &keep).unwrap();
    for optimization in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(pretrain.model.graph.clone(), pretrain.weights.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", optimization)
            .build()
            .unwrap();
        assert!(
            session
                .outputs()
                .iter()
                .map(|p| p.name.as_str())
                .eq(["prediction_logits", "sop_logits"])
        );
        let out = session
            .run(&[
                ("input_ids", &input_ids),
                ("attention_mask", &attention_mask),
                ("token_type_ids", &token_types),
            ])
            .unwrap();
        assert_eq!(out.len(), 2);
        for (output, expected, shape) in [
            (&out[0], &prediction, &[1, ids.len(), VOCAB][..]),
            (&out[1], &sop, &[1, 2][..]),
        ] {
            assert_eq!(output.shape, shape);
            let actual = output.to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (a - b).abs() < 4e-4,
                    "{optimization}[{i}]: Native={a} scalar={b}"
                );
            }
        }
    }
    check_native(
        &masked,
        &ids,
        &types,
        &keep,
        &[1, ids.len(), VOCAB],
        &prediction,
    );
}

#[test]
fn albert_projects_narrow_embeddings_and_reuses_layers_in_group_order() {
    let weights = albert_weights();
    let ids = [2, 1, 4, 3];
    let types = [1, 0, 0, 1];
    let keep = [1, 0, 1, 1];
    let row = |name: &str, i| &weights[name].values[i * EMBED..(i + 1) * EMBED];
    let initial = reference_inputs(&weights, &ids, &types);
    for (groups, inner, depth, order) in [(2, 1, 4, [0, 0, 1, 1]), (1, 2, 2, [0, 1, 0, 1])] {
        let root = tempfile::tempdir().unwrap();
        let cfg = config("AlbertForMaskedLM", depth, groups, inner);
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &cfg,
            |name| Some(source_name(name, inner)),
            &[(
                "predictions.decoder.bias",
                &[VOCAB],
                &weights["predictions.bias"].values,
            )],
        );
        let hidden = reference_blocks(&weights, initial.clone(), &keep, EPSILON, tanh_gelu, order);
        let logits_bias = &weights["predictions.bias"].values;
        let logits: Vec<_> = hidden
            .iter()
            .flat_map(|x| {
                let transformed: Vec<_> = linear(&weights, "predictions.dense", x)
                    .into_iter()
                    .map(tanh_gelu)
                    .collect();
                let normed = norm(&weights, "predictions.LayerNorm", &transformed, EPSILON);
                (0..VOCAB).map(move |token| {
                    row("embeddings.word_embeddings.weight", token)
                        .iter()
                        .zip(&normed)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        + logits_bias[token]
                })
            })
            .collect();
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        let mlm =
            import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        for (imported, expected, output_width, output_name) in [
            (
                features,
                hidden.into_iter().flatten().collect(),
                HIDDEN,
                "hidden_states",
            ),
            (mlm, logits, VOCAB, "logits"),
        ] {
            assert_eq!(imported.model.output_name, output_name);
            assert!(
                imported
                    .weights
                    .named_initializer("predictions.decoder.bias")
                    .is_none()
            );
            assert!(
                imported
                    .weights
                    .named_initializer("predictions.decoder.weight")
                    .is_none()
            );
            for (name, tensor) in &weights {
                let key = source_name(name, inner);
                if key.starts_with("predictions.") && output_name == "hidden_states" {
                    assert!(imported.weights.named_initializer(&key).is_none());
                    continue;
                }
                let weight = imported
                    .weights
                    .named_initializer(&key)
                    .unwrap_or_else(|| panic!("missing {key}"));
                assert_eq!(weight.weight().dims(), tensor.shape);
                assert_eq!(
                    imported.weights.bytes(weight.weight()).unwrap(),
                    tensor
                        .values
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>()
                );
                assert!(
                    imported
                        .weights
                        .external_mmap_provenance(weight.weight())
                        .is_some()
                );
            }
            check_native(
                &imported,
                &ids,
                &types,
                &keep,
                &[1, ids.len(), output_width],
                &expected,
            );
        }
    }
}

#[test]
fn albert_classifiers_preserve_original_pooling_and_raw_label_order() {
    let ids = [2, 1, 4, 3];
    let types = [1, 0, 0, 1];
    let keep = [1, 0, 1, 1];
    let labels = 3;
    for sequence in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let mut weights = albert_weights();
        weights.retain(|name, _| !name.starts_with("predictions."));
        for (role, out, seed) in [("pooler", HIDDEN, 3), ("classifier", labels, 9)] {
            if role == "pooler" && !sequence {
                continue;
            }
            for (suffix, shape) in [("weight", vec![out, HIDDEN]), ("bias", vec![out])] {
                let values = (0..shape.iter().product())
                    .map(|i| ((i * 13 + seed * 3) % 17) as f32 * 0.06 - 0.43)
                    .collect();
                weights.insert(format!("{role}.{suffix}"), SourceTensor { shape, values });
            }
        }
        let class = if sequence {
            "AlbertForSequenceClassification"
        } else {
            "AlbertForTokenClassification"
        };
        let import = |path: &std::path::Path| {
            let admission = Arc::new(Admission);
            if sequence {
                import_sequence_classification_checkpoint(path, admission, ImportOptions::default())
            } else {
                import_token_classification_checkpoint(path, admission, ImportOptions::default())
            }
        };
        let mut cfg = config(class, 2, 1, 2);
        cfg["id2label"] = json!({"0": "end", "1": "begin", "2": "inside"});
        cfg["label2id"] = json!({"end": 0, "begin": 1, "inside": 2});
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &cfg,
            |name| Some(source_name(name, 2)),
            &[],
        );
        let hidden = reference_blocks(
            &weights,
            reference_inputs(&weights, &ids, &types),
            &keep,
            EPSILON,
            tanh_gelu,
            [0, 1, 0, 1],
        );
        let (expected, output_shape) = if sequence {
            let pooled = linear(&weights, "pooler", &hidden[0])
                .into_iter()
                .map(f32::tanh)
                .collect::<Vec<_>>();
            (linear(&weights, "classifier", &pooled), vec![1, labels])
        } else {
            (
                hidden
                    .iter()
                    .flat_map(|x| linear(&weights, "classifier", x))
                    .collect(),
                vec![1, ids.len(), labels],
            )
        };
        let imported = import(root.path()).unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(imported.model.output_name, "logits");
        for key in [
            "classifier.weight",
            "classifier.bias",
            "pooler.weight",
            "pooler.bias",
        ] {
            let name = source_name(key, 2);
            if let Some(tensor) = weights.get(key) {
                let bound = imported.weights.named_initializer(&name).unwrap();
                assert_eq!(bound.weight().dims(), tensor.shape);
                assert_eq!(
                    imported.weights.bytes(bound.weight()).unwrap(),
                    tensor
                        .values
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>()
                );
                assert!(
                    imported
                        .weights
                        .external_mmap_provenance(bound.weight())
                        .is_some()
                );
            } else {
                assert!(imported.weights.named_initializer(&name).is_none());
            }
        }
        check_native(&imported, &ids, &types, &keep, &output_shape, &expected);
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        assert!(
            features
                .weights
                .named_initializer("classifier.weight")
                .is_none()
        );
        assert!(
            features
                .weights
                .named_initializer("albert.pooler.weight")
                .is_none()
        );
        check_native(
            &features,
            &ids,
            &types,
            &keep,
            &[1, ids.len(), HIDDEN],
            &hidden.into_iter().flatten().collect::<Vec<_>>(),
        );
        if sequence {
            let invalid = tempfile::tempdir().unwrap();
            cfg["label2id"]["end"] = json!(2);
            write_mapped_checkpoint(
                invalid.path(),
                &weights,
                &cfg,
                |name| Some(source_name(name, 2)),
                &[],
            );
            let error = import(invalid.path())
                .err()
                .expect("ALBERT must reject conflicting label maps before binding");
            assert!(format!("{error:#}").contains("label2id must be a one-to-one mapping"));
        }
    }
}
