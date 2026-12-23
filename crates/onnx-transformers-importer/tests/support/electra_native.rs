use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, SourceTensor, VOCAB,
    Weights, add, albert::check_native, gelu_exact, linear, norm, reference_blocks, tanh_gelu,
    weights, write_mapped_checkpoint,
};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_masked_lm_checkpoint,
    import_replaced_token_detection_checkpoint, import_sequence_classification_checkpoint,
    import_token_classification_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

const LABELS: usize = 3;
const IDS: [i64; 4] = [2, 1, 4, 3];
const TYPES: [i64; 4] = [1, 0, 0, 1];
const KEEP: [i64; 4] = [1, 0, 1, 1];
const WORDS: &str = "embeddings.word_embeddings.weight";

fn tensor(weights: &mut Weights, key: &str, dims: &[usize], seed: usize) {
    let values = (0..dims.iter().product())
        .map(|i| ((i * 13 + seed * 5) % 29) as f32 * 0.081 - 0.92)
        .collect();
    weights.insert(
        key.into(),
        SourceTensor {
            shape: dims.to_vec(),
            values,
        },
    );
}

fn affine(weights: &mut Weights, stem: &str, out: usize, input: usize, seed: usize) {
    tensor(weights, &format!("{stem}.weight"), &[out, input], seed);
    tensor(weights, &format!("{stem}.bias"), &[out], seed + 1);
}

fn fixture(embed: usize) -> Weights {
    let mut w = weights();
    for (name, tensor) in &mut w {
        if name.starts_with("embeddings.") {
            let rows = tensor.values.len() / HIDDEN;
            *tensor.shape.last_mut().unwrap() = embed;
            tensor.values = (0..rows * embed)
                .map(|i| tensor.values[i % tensor.values.len()])
                .collect();
        }
    }
    if embed != HIDDEN {
        affine(&mut w, "embeddings_project", HIDDEN, embed, 4);
    }
    w
}

fn reference(weights: &Weights, embed: usize) -> Vec<Vec<f32>> {
    let row = |name: &str, i| &weights[name].values[i * embed..(i + 1) * embed];
    let rows = IDS
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let x = add(
                &add(
                    row(WORDS, id as usize),
                    row("embeddings.token_type_embeddings.weight", TYPES[i] as usize),
                ),
                row("embeddings.position_embeddings.weight", i),
            );
            let x = norm(weights, "embeddings.LayerNorm", &x, EPSILON);
            if embed == HIDDEN {
                x
            } else {
                linear(weights, "embeddings_project", &x)
            }
        })
        .collect();
    reference_blocks(weights, rows, &KEEP, EPSILON, tanh_gelu, 0..LAYERS)
}

fn config(arch: &str, embed: usize) -> serde_json::Value {
    json!({
        "model_type":"electra", "architectures":[arch], "torch_dtype":"float32",
        "embedding_size":embed, "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE,
        "num_hidden_layers":LAYERS, "num_attention_heads":HEADS, "vocab_size":VOCAB,
        "max_position_embeddings":POSITIONS, "type_vocab_size":2, "hidden_act":"gelu_new",
        "layer_norm_eps":EPSILON, "num_labels":LABELS
    })
}

fn key(name: &str) -> String {
    if name.starts_with("embeddings") || name.starts_with("encoder.") {
        format!("electra.{name}")
    } else {
        name.to_owned()
    }
}

#[test]
fn electra_generator_preserves_wide_embeddings_and_uses_exact_gelu_with_tied_weights() {
    let embed = HIDDEN + 3;
    let root = tempfile::tempdir().unwrap();
    let mut w = fixture(embed);
    affine(&mut w, "generator_predictions.dense", embed, HIDDEN, 10);
    tensor(
        &mut w,
        "generator_predictions.LayerNorm.weight",
        &[embed],
        7,
    );
    tensor(&mut w, "generator_predictions.LayerNorm.bias", &[embed], 11);
    tensor(&mut w, "generator_lm_head.bias", &[VOCAB], 13);
    let cfg = config("ElectraForMaskedLM", embed);
    write_mapped_checkpoint(root.path(), &w, &cfg, |n| Some(key(n)), &[]);
    let imported =
        import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let scores = import_replaced_token_detection_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    );
    let err = scores
        .err()
        .expect("masked generator must not be imported as a discriminator");
    assert!(format!("{err:#}").contains("not declared as a replaced-token detection checkpoint"));
    let features =
        import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let hidden = reference(&w, embed);
    let expected: Vec<_> = hidden
        .iter()
        .flat_map(|x| {
            let transformed: Vec<_> = linear(&w, "generator_predictions.dense", x)
                .into_iter()
                .map(gelu_exact)
                .collect();
            let x = norm(&w, "generator_predictions.LayerNorm", &transformed, EPSILON);
            w[WORDS]
                .values
                .chunks_exact(embed)
                .zip(&w["generator_lm_head.bias"].values)
                .map(|(row, bias)| row.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() + bias)
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(imported.model.output_name, "logits");
    assert_eq!(imported.model.output_dim, VOCAB);
    assert_eq!(features.model.output_name, "hidden_states");
    assert!(
        imported
            .weights
            .named_initializer("generator_lm_head.weight")
            .is_none()
    );
    for (name, tensor) in &w {
        let name = key(name);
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
        if name.starts_with("generator_") {
            assert!(features.weights.named_initializer(&name).is_none());
        }
    }
    check_native(
        &imported,
        &IDS,
        &TYPES,
        &KEEP,
        &[1, IDS.len(), VOCAB],
        &expected,
    );
    check_native(
        &features,
        &IDS,
        &TYPES,
        &KEEP,
        &[1, IDS.len(), HIDDEN],
        &hidden.into_iter().flatten().collect::<Vec<_>>(),
    );
}

#[test]
fn electra_classifiers_and_discriminator_preserve_task_specific_activation_and_output_rank() {
    for (class, embed) in [
        ("ElectraForSequenceClassification", HIDDEN),
        ("ElectraForTokenClassification", HIDDEN - 3),
        ("ElectraForPreTraining", HIDDEN),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut w = fixture(embed);
        let hidden = reference(&w, embed);
        let (stem, shape, expected) = match class {
            "ElectraForSequenceClassification" => {
                affine(&mut w, "classifier.dense", HIDDEN, HIDDEN, 1);
                affine(&mut w, "classifier.out_proj", LABELS, HIDDEN, 3);
                let x: Vec<_> = linear(&w, "classifier.dense", &hidden[0])
                    .into_iter()
                    .map(gelu_exact)
                    .collect();
                (
                    "classifier.",
                    vec![1, LABELS],
                    linear(&w, "classifier.out_proj", &x),
                )
            }
            "ElectraForTokenClassification" => {
                affine(&mut w, "classifier", LABELS, HIDDEN, 7);
                (
                    "classifier.",
                    vec![1, IDS.len(), LABELS],
                    hidden
                        .iter()
                        .flat_map(|x| linear(&w, "classifier", x))
                        .collect(),
                )
            }
            _ => {
                affine(&mut w, "discriminator_predictions.dense", HIDDEN, HIDDEN, 4);
                affine(
                    &mut w,
                    "discriminator_predictions.dense_prediction",
                    1,
                    HIDDEN,
                    7,
                );
                (
                    "discriminator_predictions.",
                    vec![1, IDS.len()],
                    hidden
                        .iter()
                        .flat_map(|x| {
                            let x: Vec<_> = linear(&w, "discriminator_predictions.dense", x)
                                .into_iter()
                                .map(tanh_gelu)
                                .collect();
                            linear(&w, "discriminator_predictions.dense_prediction", &x)
                        })
                        .collect(),
                )
            }
        };
        let cfg = config(class, embed);
        write_mapped_checkpoint(root.path(), &w, &cfg, |n| Some(key(n)), &[]);
        let import = match class {
            "ElectraForSequenceClassification" => import_sequence_classification_checkpoint,
            "ElectraForTokenClassification" => import_token_classification_checkpoint,
            _ => import_replaced_token_detection_checkpoint,
        };
        let imported = import(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.model.output_name, "logits");
        assert_eq!(features.model.output_name, "hidden_states");
        for name in w.keys().filter(|n| n.starts_with(stem)) {
            assert!(imported.weights.named_initializer(name).is_some());
            assert!(features.weights.named_initializer(name).is_none());
        }
        check_native(&imported, &IDS, &TYPES, &KEEP, &shape, &expected);
        check_native(
            &features,
            &IDS,
            &TYPES,
            &KEEP,
            &[1, IDS.len(), HIDDEN],
            &hidden.into_iter().flatten().collect::<Vec<_>>(),
        );
    }
}
