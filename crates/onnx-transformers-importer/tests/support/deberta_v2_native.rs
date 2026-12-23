use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, SourceTensor, VOCAB,
    Weights, add, gelu_exact, linear, norm, weights, write_mapped_checkpoint_with_positions,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_sequence_classification_checkpoint,
};
use serde_json::{Value, json};
use std::sync::Arc;

const TABLE: &str = "encoder.rel_embeddings.weight";
const REL_NORM: &str = "encoder.LayerNorm";
const LABELS: usize = 3;
const IDS: [i64; 5] = [2, 1, 3, 4, 0];
const KEEP: [i64; 5] = [1, 0, 1, 0, 1];

fn put(w: &mut Weights, key: String, shape: &[usize], seed: usize) {
    let values = (0..shape.iter().product())
        .map(|i| ((i * 13 + seed * 5) % 29) as f32 * 0.083 - 0.87)
        .collect();
    w.insert(
        key,
        SourceTensor {
            shape: shape.to_vec(),
            values,
        },
    );
}

fn affine(w: &mut Weights, stem: &str, width: usize, seed: usize) {
    put(w, format!("{stem}.weight"), &[width, HIDDEN], seed);
    put(w, format!("{stem}.bias"), &[width], seed + 1);
}

fn fixture(shared: bool) -> Weights {
    let mut w = weights();
    w.remove("embeddings.token_type_embeddings.weight");
    if shared {
        w.remove("embeddings.position_embeddings.weight");
        put(&mut w, format!("{REL_NORM}.weight"), &[HIDDEN], 2);
        put(&mut w, format!("{REL_NORM}.bias"), &[HIDDEN], 7);
    } else {
        for i in 0..LAYERS {
            affine(
                &mut w,
                &format!("encoder.layer.{i}.attention.self.pos_key_proj"),
                HIDDEN,
                i + 3,
            );
            put(
                &mut w,
                format!("encoder.layer.{i}.attention.self.pos_query_proj.weight"),
                &[HIDDEN, HIDDEN],
                i + 11,
            );
        }
    }
    let span = if shared { 4 } else { POSITIONS };
    put(&mut w, TABLE.into(), &[2 * span, HIDDEN], 18);
    affine(&mut w, "pooler.dense", HIDDEN, 13);
    affine(&mut w, "classifier", LABELS, 17);
    w
}

fn config(shared: bool) -> Value {
    json!({
        "model_type":"deberta-v2", "architectures":["DebertaV2ForSequenceClassification"],
        "hidden_size":HIDDEN, "num_attention_heads":HEADS, "intermediate_size":INTERMEDIATE,
        "num_hidden_layers":LAYERS, "vocab_size":VOCAB, "max_position_embeddings":POSITIONS,
        "type_vocab_size":0, "position_biased_input":!shared, "relative_attention":true,
        "share_att_key":shared, "position_buckets":if shared { 4 } else { -1 },
        "pos_att_type":if shared { json!(["p2c","c2p"]) } else { json!("c2p|p2c") },
        "norm_rel_ebd":if shared { "layer_norm" } else { "none" },
        "hidden_act":"gelu", "layer_norm_eps":EPSILON, "pooler_hidden_act":"gelu",
        "num_labels":LABELS, "dtype":"float32",
    })
}

fn disk_key(name: &str) -> String {
    if name.starts_with("pooler.") || name.starts_with("classifier.") {
        name.to_owned()
    } else {
        format!(
            "deberta.{}",
            name.replace(".attention.self.query.", ".attention.self.query_proj.")
                .replace(".attention.self.key.", ".attention.self.key_proj.")
                .replace(".attention.self.value.", ".attention.self.value_proj.")
        )
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn reference(w: &Weights, shared: bool) -> Vec<f32> {
    let width = HIDDEN / HEADS;
    let row = |table: &str, i| &w[table].values[i * HIDDEN..(i + 1) * HIDDEN];
    let mut state: Vec<_> = IDS
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let word = row("embeddings.word_embeddings.weight", id as usize);
            let x = if shared {
                word.to_vec()
            } else {
                add(word, row("embeddings.position_embeddings.weight", i))
            };
            let mut x = norm(w, "embeddings.LayerNorm", &x, EPSILON);
            if KEEP[i] == 0 {
                x.fill(0.)
            }
            x
        })
        .collect();
    let table: Vec<_> = w[TABLE]
        .values
        .chunks_exact(HIDDEN)
        .map(|x| {
            if shared {
                norm(w, REL_NORM, x, EPSILON)
            } else {
                x.to_vec()
            }
        })
        .collect();
    let span = table.len() as i64 / 2;
    let scale = ((3 * width) as f32).sqrt();
    // With four buckets and this fixture's short sequence, offsets 3 and 4
    // use the same outer bucket; nearer positions retain their signed offset.
    let relative = |q: usize, k: usize| {
        let offset = q as i64 - k as i64;
        let offset = if shared { offset.clamp(-3, 3) } else { offset };
        (span + offset).clamp(0, 2 * span - 1) as usize
    };
    for i in 0..LAYERS {
        let stem = |role| format!("encoder.layer.{i}.{role}");
        let projection = |weights: &[Vec<f32>], role| {
            weights
                .iter()
                .map(|x| linear(w, &stem(role), x))
                .collect::<Vec<_>>()
        };
        let q = projection(&state, "attention.self.query");
        let k = projection(&state, "attention.self.key");
        let v = projection(&state, "attention.self.value");
        let pk = projection(
            &table,
            if shared {
                "attention.self.key"
            } else {
                "attention.self.pos_key_proj"
            },
        );
        let pq = if shared {
            projection(&table, "attention.self.query")
        } else {
            let w = &w[&stem("attention.self.pos_query_proj.weight")].values;
            table
                .iter()
                .map(|x| {
                    w.chunks_exact(HIDDEN)
                        .map(|row| dot(row, x))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        state = state
            .iter()
            .enumerate()
            .map(|(token, x)| {
                let mut attended = [0.; HIDDEN];
                for h in 0..HEADS {
                    let part = h * width..(h + 1) * width;
                    let scores: Vec<_> = (0..IDS.len())
                        .map(|j| {
                            if KEEP[token] == 0 || KEEP[j] == 0 {
                                return f32::MIN;
                            }
                            let r = relative(token, j);
                            (dot(&q[token][part.clone()], &k[j][part.clone()])
                                + dot(&q[token][part.clone()], &pk[r][part.clone()])
                                + dot(&k[j][part.clone()], &pq[r][part.clone()]))
                                / scale
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = scores.iter().map(|v| (v - max).exp()).sum();
                    for (row, score) in v.iter().zip(scores) {
                        let weight = (score - max).exp() / sum;
                        for i in part.clone() {
                            attended[i] += row[i] * weight;
                        }
                    }
                }
                let residual = add(x, &linear(w, &stem("attention.output.dense"), &attended));
                let x = norm(w, &stem("attention.output.LayerNorm"), &residual, EPSILON);
                let up: Vec<_> = linear(w, &stem("intermediate.dense"), &x)
                    .into_iter()
                    .map(gelu_exact)
                    .collect();
                let residual = add(&x, &linear(w, &stem("output.dense"), &up));
                norm(w, &stem("output.LayerNorm"), &residual, EPSILON)
            })
            .collect();
    }
    state.into_iter().flatten().collect()
}

#[test]
fn deberta_v2_preserves_signed_relative_scores_and_fully_masked_queries() {
    let ids = Tensor::from_i64(&[1, IDS.len()], &IDS).unwrap();
    let mask = Tensor::from_i64(&[1, IDS.len()], &KEEP).unwrap();
    for shared in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(shared);
        let positions: Vec<_> = (0..POSITIONS as i64).collect();
        write_mapped_checkpoint_with_positions(
            root.path(),
            &w,
            &config(shared),
            |name| Some(disk_key(name)),
            &[],
            Some(("deberta.embeddings.position_ids", &positions)),
        );
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        let classifier = import_sequence_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert!(
            features
                .weights
                .named_initializer("classifier.weight")
                .is_none()
        );
        assert!(
            classifier
                .weights
                .named_initializer("deberta.embeddings.position_ids")
                .is_none()
        );
        let hidden = reference(&w, shared);
        let pooled: Vec<_> = linear(&w, "pooler.dense", &hidden[..HIDDEN])
            .into_iter()
            .map(gelu_exact)
            .collect();
        let logits = linear(&w, "classifier", &pooled);
        for (role, data) in &w {
            let weight = classifier
                .weights
                .named_initializer(&disk_key(role))
                .unwrap();
            assert_eq!(weight.weight().dims(), data.shape);
            assert_eq!(
                classifier.weights.bytes(weight.weight()).unwrap(),
                data.values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            assert!(
                classifier
                    .weights
                    .external_mmap_provenance(weight.weight())
                    .is_some()
            );
        }
        for (model, expected, shape) in [
            (&features, &hidden, vec![1, IDS.len(), HIDDEN]),
            (&classifier, &logits, vec![1, LABELS]),
        ] {
            assert_eq!(model.model.graph.opset_import(""), Some(29));
            assert!(
                model
                    .model
                    .graph
                    .nodes()
                    .values()
                    .all(|n| n.is_default_domain())
            );
            for opt in ["none", "all"] {
                let mut session = InferenceSession::builder()
                    .model_graph(model.model.graph.clone(), model.weights.clone())
                    .device(DevicePreference::Cpu)
                    .option("optimization", opt)
                    .build()
                    .unwrap();
                let output = session
                    .run(&[("input_ids", &ids), ("attention_mask", &mask)])
                    .unwrap();
                assert_eq!(output[0].shape, shape);
                let values = output[0].to_vec_f32();
                assert_eq!(values.len(), expected.len());
                for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{shared} {opt}[{i}]: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn deberta_v2_declines_convolutional_profiles_before_mapping() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(true);
    cfg["conv_kernel_size"] = json!(3);
    std::fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let error =
        import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("convolutional profiles are not the same topology");
    assert!(format!("{error:#}").contains("without a convolution layer"));
}
