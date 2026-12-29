use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, SourceTensor, VOCAB,
    Weights, add, gelu_exact, linear, norm, weights, write_mapped_checkpoint_with_positions,
};
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_masked_lm_checkpoint,
    import_sequence_classification_checkpoint,
};
use serde_json::{Value, json};
use std::sync::Arc;

const TABLE: &str = "encoder.rel_embeddings.weight";
const REL_NORM: &str = "encoder.LayerNorm";
const LABELS: usize = 3;
const IDS: [i64; 5] = [2, 1, 3, 4, 0];
const KEEP: [i64; 5] = [1, 0, 1, 0, 1];
const TYPES: [i64; 5] = [0, 1, 1, 0, 1];
const CONV: &str = "encoder.conv.conv.weight";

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
    if name.starts_with("pooler.") || name.starts_with("classifier.") || name.starts_with("cls.") {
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
    let embedding_width = w["embeddings.word_embeddings.weight"].shape[1];
    let row = |table: &str, i| &w[table].values[i * embedding_width..(i + 1) * embedding_width];
    let mut state: Vec<_> = IDS
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let word = row("embeddings.word_embeddings.weight", id as usize);
            let mut x = if shared {
                word.to_vec()
            } else {
                add(word, row("embeddings.position_embeddings.weight", i))
            };
            if w.contains_key("embeddings.token_type_embeddings.weight") {
                x = add(
                    &x,
                    row("embeddings.token_type_embeddings.weight", TYPES[i] as usize),
                );
            }
            if let Some(projection) = w.get("embeddings.embed_proj.weight") {
                x = projection
                    .values
                    .chunks_exact(embedding_width)
                    .map(|row| dot(row, &x))
                    .collect();
            }
            let mut x = norm(w, "embeddings.LayerNorm", &x, EPSILON);
            if KEEP[i] == 0 {
                x.fill(0.)
            }
            x
        })
        .collect();
    let convolution_input = w.contains_key(CONV).then(|| state.clone());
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
        } else if w.contains_key(&stem("attention.self.pos_query_proj.bias")) {
            projection(&table, "attention.self.pos_query_proj")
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
        if i == 0
            && let Some(embeddings) = &convolution_input
        {
            state = conv_reference(w, embeddings, &state);
        }
    }
    state.into_iter().flatten().collect()
}

#[test]
fn original_deberta_preserves_grouped_qkv_and_separate_query_value_biases() {
    let ids = Tensor::from_i64(&[1, IDS.len()], &IDS).unwrap();
    let mask = Tensor::from_i64(&[1, IDS.len()], &KEEP).unwrap();
    let width = HIDDEN / HEADS;
    for span in [2, POSITIONS] {
        let root = tempfile::tempdir().unwrap();
        let mut scalar = fixture(false);
        let table = scalar.get_mut(TABLE).unwrap();
        table.shape[0] = 2 * span;
        table.values.truncate(2 * span * HIDDEN);
        for i in 0..LAYERS {
            let stem = format!("encoder.layer.{i}.attention.self");
            scalar
                .get_mut(&format!("{stem}.key.bias"))
                .unwrap()
                .values
                .fill(0.);
            scalar
                .get_mut(&format!("{stem}.pos_key_proj.bias"))
                .unwrap()
                .values
                .fill(0.);
            put(
                &mut scalar,
                format!("{stem}.pos_query_proj.bias"),
                &[HIDDEN],
                16 + i,
            );
        }
        let mut source: Weights = scalar
            .iter()
            .map(|(key, tensor)| {
                (
                    key.clone(),
                    SourceTensor {
                        shape: tensor.shape.clone(),
                        values: tensor.values.clone(),
                    },
                )
            })
            .collect();
        for i in 0..LAYERS {
            let stem = format!("encoder.layer.{i}.attention.self");
            let mut rows = Vec::new();
            for head in 0..HEADS {
                for which in ["query", "key", "value"] {
                    let weight = &scalar[&format!("{stem}.{which}.weight")].values;
                    rows.extend_from_slice(
                        &weight[head * width * HIDDEN..(head + 1) * width * HIDDEN],
                    );
                }
            }
            source.insert(
                format!("{stem}.in_proj.weight"),
                SourceTensor {
                    shape: vec![3 * HIDDEN, HIDDEN],
                    values: rows,
                },
            );
            for which in ["query", "key", "value"] {
                source.remove(&format!("{stem}.{which}.weight")).unwrap();
                let bias = source.remove(&format!("{stem}.{which}.bias")).unwrap();
                if which != "key" {
                    source.insert(format!("{stem}.{}_bias", &which[..1]), bias);
                }
            }
            for (old, new) in [
                ("pos_key_proj.weight", "pos_proj.weight"),
                ("pos_query_proj.weight", "pos_q_proj.weight"),
                ("pos_query_proj.bias", "pos_q_proj.bias"),
            ] {
                let tensor = source.remove(&format!("{stem}.{old}")).unwrap();
                source.insert(format!("{stem}.{new}"), tensor);
            }
            source.remove(&format!("{stem}.pos_key_proj.bias")).unwrap();
        }
        let mut cfg = config(false);
        cfg["model_type"] = json!("deberta");
        cfg["architectures"] = json!(["DebertaForSequenceClassification"]);
        cfg["max_relative_positions"] = json!(span);
        cfg["tokenizer_class"] = json!("DebertaTokenizerFast");
        write_mapped_checkpoint_with_positions(
            root.path(),
            &source,
            &cfg,
            |name| Some(disk_key(name)),
            &[],
            None,
        );
        let imported = import_sequence_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        let hidden = reference(&scalar, false);
        let first: Vec<_> = linear(&scalar, "pooler.dense", &hidden[..HIDDEN])
            .into_iter()
            .map(gelu_exact)
            .collect();
        let logits = linear(&scalar, "classifier", &first);
        for (role, data) in &source {
            let name = disk_key(role);
            let bound = imported.weights.named_initializer(&name).unwrap();
            assert_eq!(bound.weight().dims(), data.shape);
            assert_eq!(
                imported.weights.bytes(bound.weight()).unwrap(),
                data.values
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
        for (model, expected, shape) in [
            (&features, &hidden, vec![1, IDS.len(), HIDDEN]),
            (&imported, &logits, vec![1, LABELS]),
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
                    .model_graph(
                        super::quality::checked(model.model.graph.clone()),
                        model.weights.clone(),
                    )
                    .execution_provider(crate::cpu_for_test(opt))
                    .build()
                    .unwrap();
                let out = session
                    .run(&[("input_ids", &ids), ("attention_mask", &mask)])
                    .unwrap();
                assert_eq!(out[0].shape, shape);
                let actual = out[0].to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{span} {opt}[{i}]: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}

fn conv_reference(w: &Weights, embeddings: &[Vec<f32>], first: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let weight = &w[CONV];
    let [_, inputs, kernel] = *weight.shape.as_slice() else {
        panic!("rank-three Conv fixture")
    };
    first
        .iter()
        .enumerate()
        .map(|(t, residual)| {
            let branch: Vec<_> = (0..HIDDEN)
                .map(|out| {
                    if KEEP[t] != 1 {
                        return 0.;
                    }
                    let start = out / inputs * inputs;
                    let mut accum = w["encoder.conv.conv.bias"].values[out];
                    for input in 0..inputs {
                        for k in 0..kernel {
                            if let Some(s) = (t + k)
                                .checked_sub(kernel / 2)
                                .filter(|&s| s < embeddings.len())
                            {
                                accum += embeddings[s][start + input]
                                    * weight.values[(out * inputs + input) * kernel + k];
                            }
                        }
                    }
                    accum.tanh()
                })
                .collect();
            let mut x = norm(
                w,
                "encoder.conv.LayerNorm",
                &add(residual, &branch),
                EPSILON,
            );
            if KEEP[t] == 0 {
                x.fill(0.);
            }
            x
        })
        .collect()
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
                    .model_graph(
                        super::quality::checked(model.model.graph.clone()),
                        model.weights.clone(),
                    )
                    .execution_provider(crate::cpu_for_test(opt))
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
fn deberta_v2_rejects_even_convolution_kernels_before_mapping() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(true);
    cfg["conv_kernel_size"] = json!(2);
    std::fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let error =
        import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("even convolution kernels do not preserve the source sequence length");
    assert!(format!("{error:#}").contains("require an odd Int64 kernel"));
}

#[test]
fn deberta_v2_preserves_grouped_first_layer_convolution_and_projected_mlm() {
    const EMBED: usize = 3;
    let root = tempfile::tempdir().unwrap();
    let mut w = fixture(false);
    w.retain(|name, _| !(name.starts_with("classifier.") || name.starts_with("pooler.")));
    for role in [
        "embeddings.word_embeddings.weight",
        "embeddings.position_embeddings.weight",
    ] {
        let tensor = w.get_mut(role).unwrap();
        tensor.shape[1] = EMBED;
        tensor.values = tensor
            .values
            .chunks_exact(HIDDEN)
            .flat_map(|row| row[..EMBED].iter().copied())
            .collect();
    }
    for (name, dims, seed) in [
        ("embeddings.embed_proj.weight", &[HIDDEN, EMBED][..], 5),
        (
            "embeddings.token_type_embeddings.weight",
            &[2, EMBED][..],
            8,
        ),
        (CONV, &[HIDDEN, HIDDEN / 2, 3][..], 11),
        ("encoder.conv.conv.bias", &[HIDDEN][..], 12),
        ("encoder.conv.LayerNorm.weight", &[HIDDEN][..], 13),
        ("encoder.conv.LayerNorm.bias", &[HIDDEN][..], 14),
        (
            "cls.predictions.transform.dense.weight",
            &[EMBED, HIDDEN][..],
            16,
        ),
        ("cls.predictions.transform.dense.bias", &[EMBED][..], 17),
        (
            "cls.predictions.transform.LayerNorm.weight",
            &[EMBED][..],
            18,
        ),
        ("cls.predictions.transform.LayerNorm.bias", &[EMBED][..], 19),
        ("cls.predictions.bias", &[VOCAB][..], 20),
    ] {
        put(&mut w, name.into(), dims, seed);
    }
    let mut cfg = config(false);
    cfg["architectures"] = json!(["DebertaV2ForMaskedLM"]);
    cfg["embedding_size"] = json!(EMBED);
    cfg["type_vocab_size"] = json!(2);
    cfg["conv_kernel_size"] = json!(3);
    cfg["conv_groups"] = json!(2);
    cfg["conv_act"] = json!("tanh");
    write_mapped_checkpoint_with_positions(
        root.path(),
        &w,
        &cfg,
        |name| Some(disk_key(name)),
        &[],
        None,
    );
    let features =
        import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let mlm =
        import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(features.model.graph.opset_import(""), Some(29));
    assert!(
        features
            .model
            .graph
            .nodes()
            .values()
            .all(|n| n.is_default_domain())
    );
    let conv: Vec<_> = features
        .model
        .graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "Conv")
        .collect();
    assert_eq!(conv.len(), 1);
    assert_eq!(
        conv[0].attr("group").and_then(nxrt_ir::Attribute::as_int),
        Some(2)
    );
    for role in [
        CONV,
        "embeddings.embed_proj.weight",
        "embeddings.token_type_embeddings.weight",
    ] {
        let name = disk_key(role);
        let bound = features.weights.named_initializer(&name).unwrap();
        assert_eq!(bound.weight().dims(), w[role].shape);
        assert_eq!(
            features.weights.bytes(bound.weight()).unwrap(),
            w[role]
                .values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert!(
            features
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
    }
    assert!(
        features
            .weights
            .named_initializer("cls.predictions.bias")
            .is_none()
    );
    let hidden = reference(&w, false);
    let logits: Vec<_> = hidden
        .chunks_exact(HIDDEN)
        .flat_map(|x| {
            let h: Vec<_> = linear(&w, "cls.predictions.transform.dense", x)
                .into_iter()
                .map(gelu_exact)
                .collect();
            let h = norm(&w, "cls.predictions.transform.LayerNorm", &h, EPSILON);
            w["embeddings.word_embeddings.weight"]
                .values
                .chunks_exact(EMBED)
                .zip(&w["cls.predictions.bias"].values)
                .map(|(row, bias)| dot(row, &h) + bias)
                .collect::<Vec<_>>()
        })
        .collect();
    let shape = [1, IDS.len()];
    let input = Tensor::from_i64(&shape, &IDS).unwrap();
    let mask = Tensor::from_i64(&shape, &KEEP).unwrap();
    let segments = Tensor::from_i64(&shape, &TYPES).unwrap();
    for (model, expected, width) in [(&features, &hidden, HIDDEN), (&mlm, &logits, VOCAB)] {
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(
                    super::quality::checked(model.model.graph.clone()),
                    model.weights.clone(),
                )
                .execution_provider(crate::cpu_for_test(opt))
                .build()
                .unwrap();
            let output = session
                .run(&[
                    ("input_ids", &input),
                    ("attention_mask", &mask),
                    ("token_type_ids", &segments),
                ])
                .unwrap();
            assert_eq!(output[0].shape, [1, IDS.len(), width]);
            let values = output[0].to_vec_f32();
            assert_eq!(values.len(), expected.len());
            for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
                assert!((a - b).abs() < 5e-4, "{opt}[{i}]: Native={a} scalar={b}");
            }
        }
    }
}
