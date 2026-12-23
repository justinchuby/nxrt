use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, SourceTensor, VOCAB,
    Weights,
    albert::{EMBED, albert_weights, check_native, reference_inputs},
    gelu_exact, linear, norm, reference_blocks, write_mapped_checkpoint,
};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_masked_lm_checkpoint,
    import_sequence_classification_checkpoint, import_token_classification_checkpoint,
};
use serde_json::{Value, json};
use std::sync::Arc;

const OUTPUT_WIDTH: usize = HIDDEN + 3;
const LABELS: usize = 3;
const IDS: [i64; 4] = [3, 4, 2, 1];
const TYPES: [i64; 4] = [0, 1, 0, 1];
const KEEP: [i64; 4] = [1, 1, 0, 1];

fn config(class: &str) -> Value {
    json!({
        "model_type":"rembert", "architectures":[class], "torch_dtype":"float32",
        "embedding_size":EMBED, "input_embedding_size":EMBED, "output_embedding_size":OUTPUT_WIDTH,
        "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE, "num_hidden_layers":LAYERS,
        "num_attention_heads":HEADS, "vocab_size":VOCAB, "max_position_embeddings":POSITIONS,
        "type_vocab_size":2, "hidden_act":"gelu", "layer_norm_eps":EPSILON, "num_labels":LABELS
    })
}

fn fixture() -> Weights {
    let mut weights = albert_weights();
    weights.retain(|name, _| !name.starts_with("predictions."));
    weights
}

fn put(w: &mut Weights, name: &str, dims: &[usize], seed: usize) {
    let values = (0..dims.iter().product())
        .map(|i| ((i * 13 + seed * 5) % 29) as f32 * 0.079 - 0.91)
        .collect();
    w.insert(
        name.into(),
        SourceTensor {
            shape: dims.to_vec(),
            values,
        },
    );
}

fn key(name: &str) -> String {
    if name.starts_with("cls.") || name.starts_with("classifier.") {
        name.to_owned()
    } else {
        format!("rembert.{name}")
    }
}

fn reference(w: &Weights) -> Vec<Vec<f32>> {
    reference_blocks(
        w,
        reference_inputs(w, &IDS, &TYPES),
        &KEEP,
        EPSILON,
        gelu_exact,
        0..LAYERS,
    )
}

#[test]
fn rembert_masked_lm_preserves_its_distinct_untied_output_embedding_matrix() {
    let root = tempfile::tempdir().unwrap();
    let mut w = fixture();
    for (name, dims, seed) in [
        (
            "cls.predictions.dense.weight",
            &[OUTPUT_WIDTH, HIDDEN][..],
            1,
        ),
        ("cls.predictions.dense.bias", &[OUTPUT_WIDTH][..], 2),
        ("cls.predictions.LayerNorm.weight", &[OUTPUT_WIDTH][..], 3),
        ("cls.predictions.LayerNorm.bias", &[OUTPUT_WIDTH][..], 4),
        (
            "cls.predictions.decoder.weight",
            &[VOCAB, OUTPUT_WIDTH][..],
            5,
        ),
        ("cls.predictions.decoder.bias", &[VOCAB][..], 6),
    ] {
        put(&mut w, name, dims, seed);
    }
    let mut cfg = config("RemBertForMaskedLM");
    write_mapped_checkpoint(root.path(), &w, &cfg, |n| Some(key(n)), &[]);
    let bare = tempfile::tempdir().unwrap();
    write_mapped_checkpoint(
        bare.path(),
        &w,
        &config("RemBertModel"),
        |n| (!n.starts_with("cls.")).then(|| n.to_owned()),
        &[],
    );
    let masked =
        import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let features =
        import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let base =
        import_encoder_checkpoint(bare.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let hidden = reference(&w);
    let expected: Vec<_> = hidden
        .iter()
        .flat_map(|x| {
            let x: Vec<_> = linear(&w, "cls.predictions.dense", x)
                .into_iter()
                .map(gelu_exact)
                .collect();
            let x = norm(&w, "cls.predictions.LayerNorm", &x, EPSILON);
            linear(&w, "cls.predictions.decoder", &x)
        })
        .collect();
    assert_eq!(masked.model.output_name, "logits");
    assert_eq!(features.model.output_name, "hidden_states");
    for (name, tensor) in &w {
        let name = key(name);
        let bound = masked.weights.named_initializer(&name).unwrap();
        assert_eq!(bound.weight().dims(), tensor.shape);
        assert_eq!(
            masked.weights.bytes(bound.weight()).unwrap(),
            tensor
                .values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert!(
            masked
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
        if name.starts_with("cls.") {
            assert!(features.weights.named_initializer(&name).is_none());
        }
    }
    check_native(
        &masked,
        &IDS,
        &TYPES,
        &KEEP,
        &[1, IDS.len(), VOCAB],
        &expected,
    );
    let hidden: Vec<_> = hidden.into_iter().flatten().collect();
    for imported in [&features, &base] {
        check_native(
            imported,
            &IDS,
            &TYPES,
            &KEEP,
            &[1, IDS.len(), HIDDEN],
            &hidden,
        );
    }

    let invalid = tempfile::tempdir().unwrap();
    cfg["tie_word_embeddings"] = json!(true);
    std::fs::write(invalid.path().join("config.json"), cfg.to_string()).unwrap();
    let error = import_masked_lm_checkpoint(
        invalid.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .err()
    .expect("asymmetric embeddings must not be tied");
    assert!(format!("{error:#}").contains("uses an independent vocabulary matrix"));
}

#[test]
fn rembert_classifiers_preserve_first_token_pooling_and_per_token_label_shapes() {
    for sequence in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let mut w = fixture();
        put(&mut w, "classifier.weight", &[LABELS, HIDDEN], 4);
        put(&mut w, "classifier.bias", &[LABELS], 5);
        let hidden = reference(&w);
        let import = if sequence {
            import_sequence_classification_checkpoint
        } else {
            import_token_classification_checkpoint
        };
        let (class, shape, expected) = if sequence {
            put(&mut w, "pooler.dense.weight", &[HIDDEN, HIDDEN], 7);
            put(&mut w, "pooler.dense.bias", &[HIDDEN], 8);
            let pooled: Vec<_> = linear(&w, "pooler.dense", &hidden[0])
                .into_iter()
                .map(f32::tanh)
                .collect();
            (
                "RemBertForSequenceClassification",
                vec![1, LABELS],
                linear(&w, "classifier", &pooled),
            )
        } else {
            (
                "RemBertForTokenClassification",
                vec![1, IDS.len(), LABELS],
                hidden
                    .iter()
                    .flat_map(|x| linear(&w, "classifier", x))
                    .collect(),
            )
        };
        write_mapped_checkpoint(root.path(), &w, &config(class), |n| Some(key(n)), &[]);
        let classifier = import(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        assert!(
            classifier
                .weights
                .named_initializer("classifier.weight")
                .is_some()
        );
        assert!(
            features
                .weights
                .named_initializer("classifier.weight")
                .is_none()
        );
        assert!(
            features
                .weights
                .named_initializer("rembert.pooler.dense.weight")
                .is_none()
        );
        check_native(&classifier, &IDS, &TYPES, &KEEP, &shape, &expected);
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
