use super::{
    Admission, EPSILON, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, SourceTensor, VOCAB, Weights, add,
    albert::check_native, linear, norm, reference_blocks_with_qkv, tanh_gelu, weights,
    write_mapped_checkpoint,
};
use nxrt_ir::Attribute;
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_masked_lm_checkpoint,
    import_sequence_classification_checkpoint, import_token_classification_checkpoint,
};
use serde_json::{Value, json};
use std::sync::Arc;

const TABLE: &str = "encoder.embed_positions.weight";
const WORDS: &str = "embeddings.word_embeddings.weight";
const TRANSFORM: &str = "cls.predictions.transform.dense";
const HEAD_NORM: &str = "cls.predictions.transform.LayerNorm";
const EMBED: usize = 3;
const LABELS: usize = 3;
const IDS: [i64; 4] = [3, 4, 2, 1];
const TYPES: [i64; 4] = [0, 1, 0, 1];
const KEEP: [i64; 4] = [1, 0, 1, 1];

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

fn affine(w: &mut Weights, name: &str, out: usize, input: usize, seed: usize) {
    put(w, &format!("{name}.weight"), &[out, input], seed);
    put(w, &format!("{name}.bias"), &[out], seed + 1);
}

fn fixture(embed: usize) -> Weights {
    let mut w = weights();
    w.remove("embeddings.position_embeddings.weight");
    if embed != HIDDEN {
        for (name, tensor) in &mut w {
            if name.starts_with("embeddings.") {
                *tensor.shape.last_mut().unwrap() = embed;
                tensor.values = tensor
                    .values
                    .chunks_exact(HIDDEN)
                    .flat_map(|row| row[..embed].iter().copied())
                    .collect();
            }
        }
        affine(&mut w, "embeddings_project", HIDDEN, embed, 6);
    }

    // Distinct phase bands and a nonzero phase at position zero distinguish
    // the original table from regenerated constants, swapped halves or pairing.
    let phases = (0..POSITIONS)
        .flat_map(|row| {
            let angles = [0.24 + row as f32 * 0.82, -0.37 + row as f32 * 0.43];
            angles.map(f32::sin).into_iter().chain(angles.map(f32::cos))
        })
        .collect();
    w.insert(
        TABLE.into(),
        SourceTensor {
            shape: vec![POSITIONS, HIDDEN],
            values: phases,
        },
    );
    w
}

fn config(class: &str, embed: usize, rotate_value: bool) -> Value {
    json!({
        "model_type":"roformer", "architectures":[class], "torch_dtype":"float32",
        "embedding_size":embed, "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE,
        "num_hidden_layers":LAYERS, "num_attention_heads":1, "vocab_size":VOCAB,
        "max_position_embeddings":POSITIONS, "type_vocab_size":2, "hidden_act":"gelu_new",
        "layer_norm_eps":EPSILON, "rotary_value":rotate_value, "num_labels":LABELS
    })
}

fn key(name: &str) -> String {
    if name.starts_with("cls.") || name.starts_with("classifier.") {
        name.to_owned()
    } else {
        format!("roformer.{name}")
    }
}

fn reference(w: &Weights, embed: usize, rotate_value: bool) -> Vec<Vec<f32>> {
    let row = |name: &str, i| &w[name].values[i * embed..(i + 1) * embed];
    let state = IDS
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let x = add(
                row(WORDS, id as usize),
                row("embeddings.token_type_embeddings.weight", TYPES[i] as usize),
            );
            let x = norm(w, "embeddings.LayerNorm", &x, EPSILON);
            if embed == HIDDEN {
                x
            } else {
                linear(w, "embeddings_project", &x)
            }
        })
        .collect();
    let rotate = |role: &str, pos: usize, x: &mut [f32]| {
        if role.ends_with(".value") && !rotate_value {
            return;
        }
        let phase = &w[TABLE].values[pos * HIDDEN..(pos + 1) * HIDDEN];
        let (sin, cos) = phase.split_at(HIDDEN / 2);
        for ((pair, &s), &c) in x.chunks_exact_mut(2).zip(sin).zip(cos) {
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * c - b * s;
            pair[1] = a * s + b * c;
        }
    };
    reference_blocks_with_qkv(
        w,
        state,
        &KEEP,
        EPSILON,
        0..LAYERS,
        (tanh_gelu, |_, _, _| 0., rotate),
        (false, 1),
    )
}

#[test]
fn roformer_preserves_original_phase_rows_and_optional_value_rotation() {
    for rotate_value in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut w = fixture(EMBED);
        affine(&mut w, TRANSFORM, EMBED, HIDDEN, 10);
        put(&mut w, &format!("{HEAD_NORM}.weight"), &[EMBED], 9);
        put(&mut w, &format!("{HEAD_NORM}.bias"), &[EMBED], 11);
        put(&mut w, "cls.predictions.bias", &[VOCAB], 13);
        let cfg = config("RoFormerForMaskedLM", EMBED, rotate_value);
        write_mapped_checkpoint(root.path(), &w, &cfg, |n| Some(key(n)), &[]);
        let masked =
            import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        let hidden = reference(&w, EMBED, rotate_value);
        let opposite = reference(&w, EMBED, !rotate_value);
        assert!(
            hidden
                .iter()
                .flatten()
                .zip(opposite.iter().flatten())
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        let expected: Vec<_> = hidden
            .iter()
            .flat_map(|x| {
                let x: Vec<_> = linear(&w, TRANSFORM, x)
                    .into_iter()
                    .map(tanh_gelu)
                    .collect();
                let x = norm(&w, HEAD_NORM, &x, EPSILON);
                w[WORDS]
                    .values
                    .chunks_exact(EMBED)
                    .zip(&w["cls.predictions.bias"].values)
                    .map(|(r, bias)| r.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>() + bias)
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(features.model.output_name, "hidden_states");
        assert_eq!(masked.model.output_name, "logits");
        assert!(
            masked
                .weights
                .named_initializer("cls.predictions.decoder.weight")
                .is_none()
        );
        assert!(
            features
                .weights
                .named_initializer("cls.predictions.bias")
                .is_none()
        );
        let table = masked.weights.named_initializer(&key(TABLE)).unwrap();
        assert_eq!(table.weight().dims(), [POSITIONS, HIDDEN]);
        assert_eq!(
            masked.weights.bytes(table.weight()).unwrap(),
            w[TABLE]
                .values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert!(
            masked
                .weights
                .external_mmap_provenance(table.weight())
                .is_some()
        );
        let rotation: Vec<_> = masked
            .model
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "RotaryEmbedding")
            .collect();
        assert_eq!(rotation.len(), LAYERS * if rotate_value { 3 } else { 2 });
        for n in &rotation {
            assert!(matches!(n.attr("interleaved"), Some(Attribute::Int(1))));
            assert_eq!(n.inputs()[1..3], rotation[0].inputs()[1..3]);
        }
        check_native(
            &masked,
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
}

#[test]
fn roformer_classifiers_use_the_source_nonlinearity_and_label_order() {
    for sequence in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let mut w = fixture(HIDDEN);
        let hidden = reference(&w, HIDDEN, false);
        let import = if sequence {
            import_sequence_classification_checkpoint
        } else {
            import_token_classification_checkpoint
        };
        let (class, shape, expected) = if sequence {
            affine(&mut w, "classifier.dense", HIDDEN, HIDDEN, 1);
            affine(&mut w, "classifier.out_proj", LABELS, HIDDEN, 2);
            let x: Vec<_> = linear(&w, "classifier.dense", &hidden[0])
                .into_iter()
                .map(tanh_gelu)
                .collect();
            (
                "RoFormerForSequenceClassification",
                vec![1, LABELS],
                linear(&w, "classifier.out_proj", &x),
            )
        } else {
            affine(&mut w, "classifier", LABELS, HIDDEN, 3);
            (
                "RoFormerForTokenClassification",
                vec![1, IDS.len(), LABELS],
                hidden
                    .iter()
                    .flat_map(|x| linear(&w, "classifier", x))
                    .collect(),
            )
        };
        write_mapped_checkpoint(
            root.path(),
            &w,
            &config(class, HIDDEN, false),
            |n| Some(key(n)),
            &[],
        );
        let classifier = import(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
        check_native(&classifier, &IDS, &TYPES, &KEEP, &shape, &expected);
    }
}

#[test]
fn roformer_rejects_an_odd_rotary_head_width_before_mapping_weights() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config("RoFormerModel", EMBED, false);
    cfg["hidden_size"] = json!(3);
    std::fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let error =
        import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("odd head width cannot pair adjacent features");
    assert!(format!("{error:#}").contains("positive even width per attention head"));
}
