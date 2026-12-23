use super::{Admission, SourceTensor, Weights, add, gelu_exact, write_mapped_checkpoint};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_masked_lm_checkpoint,
    import_question_answering_checkpoint, import_sequence_classification_checkpoint,
    import_token_classification_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

const HIDDEN: usize = 8;
const HEADS: usize = 2;
const WIDTH: usize = HIDDEN / HEADS;
const FF: usize = 11;
const VOCAB: usize = 7;
const EPS: f32 = 1e-5;
const IDS: [i64; 5] = [2, 1, 5, 3, 6];
const KEEP: [i64; 5] = [1, 0, 1, 1, 1];
const BASES: [f32; 3] = [97., 7., 97.];

fn fixture(bias: bool) -> Weights {
    let mut weights = Weights::new();
    let mut state = 0xafea_9186u32;
    let mut put = |name: String, shape: &[usize], norm: bool| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as f32 * (0.66 / 255.) - 0.33 + if norm { 1. } else { 0. }
            })
            .collect();
        weights.insert(
            name,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    put(
        "model.embeddings.tok_embeddings.weight".into(),
        &[VOCAB, HIDDEN],
        false,
    );
    for role in ["model.embeddings.norm", "model.final_norm", "head.norm"] {
        put(format!("{role}.weight"), &[HIDDEN], true);
        if bias {
            put(format!("{role}.bias"), &[HIDDEN], false);
        }
    }
    put("head.dense.weight".into(), &[HIDDEN, HIDDEN], false);
    if bias {
        put("head.dense.bias".into(), &[HIDDEN], false);
    } else {
        put("decoder.bias".into(), &[VOCAB], false);
    }
    for index in 0..BASES.len() {
        let stem = format!("model.layers.{index}");
        for role in ["attn_norm", "mlp_norm"] {
            if index != 0 || role != "attn_norm" {
                put(format!("{stem}.{role}.weight"), &[HIDDEN], true);
                if bias {
                    put(format!("{stem}.{role}.bias"), &[HIDDEN], false);
                }
            }
        }
        for (role, out, input) in [
            ("attn.Wqkv", 3 * HIDDEN, HIDDEN),
            ("attn.Wo", HIDDEN, HIDDEN),
            ("mlp.Wi", 2 * FF, HIDDEN),
            ("mlp.Wo", HIDDEN, FF),
        ] {
            put(format!("{stem}.{role}.weight"), &[out, input], false);
            if bias {
                put(format!("{stem}.{role}.bias"), &[out], false);
            }
        }
    }
    weights
}

fn linear(w: &Weights, role: &str, x: &[f32]) -> Vec<f32> {
    let bias = w.get(&format!("{role}.bias"));
    w[&format!("{role}.weight")]
        .values
        .chunks_exact(x.len())
        .enumerate()
        .map(|(i, row)| {
            row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + bias.map_or(0., |b| b.values[i])
        })
        .collect()
}

fn norm(w: &Weights, role: &str, x: &[f32]) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n;
    let scale = &w[&format!("{role}.weight")].values;
    let bias = w.get(&format!("{role}.bias"));
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            scale[i] * ((v - mean) / (var + EPS).sqrt()) + bias.map_or(0., |b| b.values[i])
        })
        .collect()
}

fn rotate(x: &mut [f32], pos: usize, base: f32) {
    for head in x.chunks_exact_mut(WIDTH) {
        let (first, last) = head.split_at_mut(WIDTH / 2);
        for (band, (real, imaginary)) in first.iter_mut().zip(last).enumerate() {
            let angle = pos as f32 / base.powf(2. * band as f32 / WIDTH as f32);
            let (sin, cos) = angle.sin_cos();
            (*real, *imaginary) = (
                *real * cos - *imaginary * sin,
                *imaginary * cos + *real * sin,
            );
        }
    }
}

fn reference(w: &Weights, keep: &[i64]) -> (Vec<f32>, Vec<f32>) {
    let embedding = &w["model.embeddings.tok_embeddings.weight"].values;
    let mut hidden: Vec<_> = IDS
        .iter()
        .map(|&id| {
            norm(
                w,
                "model.embeddings.norm",
                &embedding[id as usize * HIDDEN..(id as usize + 1) * HIDDEN],
            )
        })
        .collect();
    for (layer, base) in BASES.into_iter().enumerate() {
        let stem = format!("model.layers.{layer}");
        let role = |name| format!("{stem}.{name}");
        let qkv = hidden
            .iter()
            .enumerate()
            .map(|(position, x)| {
                let x = if layer == 0 {
                    x.clone()
                } else {
                    norm(w, &role("attn_norm"), x)
                };
                let mut projected = linear(w, &role("attn.Wqkv"), &x);
                rotate(&mut projected[..HIDDEN], position, base);
                rotate(&mut projected[HIDDEN..2 * HIDDEN], position, base);
                projected
            })
            .collect::<Vec<_>>();
        for (i, row) in hidden.iter_mut().enumerate() {
            let mut attended = [0.; HIDDEN];
            for h in 0..HEADS {
                let start = h * WIDTH;
                let end = start + WIDTH;
                let scores: Vec<_> = qkv
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| keep[*j] != 0 && (layer != 1 || i.abs_diff(*j) <= 1))
                    .map(|(j, qkv_j)| {
                        let score = qkv[i][start..end]
                            .iter()
                            .zip(&qkv_j[HIDDEN + start..HIDDEN + end])
                            .map(|(q, k)| q * k)
                            .sum::<f32>()
                            / (WIDTH as f32).sqrt();
                        (j, score)
                    })
                    .collect();
                let max = scores
                    .iter()
                    .map(|(_, score)| *score)
                    .fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = scores.iter().map(|(_, score)| (score - max).exp()).sum();
                for (j, score) in scores {
                    let p = (score - max).exp() / sum;
                    for column in start..end {
                        attended[column] += p * qkv[j][2 * HIDDEN + column];
                    }
                }
            }
            let residual = add(row, &linear(w, &role("attn.Wo"), &attended));
            let wi = linear(w, &role("mlp.Wi"), &norm(w, &role("mlp_norm"), &residual));
            let activated = wi[..FF]
                .iter()
                .zip(&wi[FF..])
                .map(|(&gate, &up)| gelu_exact(gate) * up)
                .collect::<Vec<_>>();
            *row = add(&residual, &linear(w, &role("mlp.Wo"), &activated));
        }
    }
    let final_rows: Vec<_> = hidden
        .iter()
        .map(|x| norm(w, "model.final_norm", x))
        .collect();
    let logits = final_rows
        .iter()
        .flat_map(|x| {
            let transformed: Vec<_> = linear(w, "head.dense", x)
                .into_iter()
                .map(gelu_exact)
                .collect();
            let r = norm(w, "head.norm", &transformed);
            embedding
                .chunks_exact(HIDDEN)
                .enumerate()
                .map(move |(token, row)| {
                    row.iter().zip(&r).map(|(a, b)| a * b).sum::<f32>()
                        + w.get("decoder.bias").map_or(0., |b| b.values[token])
                })
        })
        .collect();
    (final_rows.into_iter().flatten().collect(), logits)
}

#[test]
fn modernbert_retains_fused_geglu_and_distinct_rotary_windows_with_padding() {
    for current in [false, true] {
        let weights = fixture(current);
        let root = tempfile::tempdir().unwrap();
        let mut cfg = json!({
            "model_type":"modernbert", "architectures":["ModernBertForMaskedLM"],
            "hidden_size":HIDDEN, "num_attention_heads":HEADS, "intermediate_size":FF,
            "num_hidden_layers":BASES.len(), "vocab_size":VOCAB, "max_position_embeddings":12,
            "local_attention":2, "norm_eps":EPS, "norm_bias":current, "attention_bias":current,
            "mlp_bias":current, "classifier_bias":current, "decoder_bias":!current, "dtype":"float32",
        });
        if current {
            cfg["layer_types"] = json!(["full_attention", "sliding_attention", "full_attention"]);
            cfg["rope_parameters"] = json!({
                "full_attention":{"rope_type":"default","rope_theta":BASES[0]},
                "sliding_attention":{"rope_type":"default","rope_theta":BASES[1]},
            });
        } else {
            cfg["global_attn_every_n_layers"] = json!(2);
            cfg["global_rope_theta"] = json!(BASES[0]);
            cfg["local_rope_theta"] = json!(BASES[1]);
            cfg["layer_norm_eps"] = json!(EPS);
            cfg["position_embedding_type"] = json!("absolute");
        }
        write_mapped_checkpoint(root.path(), &weights, &cfg, |n| Some(n.into()), &[]);
        let (hidden, logits) = reference(&weights, &KEEP);
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        let mlm =
            import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        for (imported, expected, width, masked) in [
            (features, hidden, HIDDEN, false),
            (mlm, logits, VOCAB, true),
        ] {
            assert_eq!(imported.model.graph.opset_import(""), Some(29));
            assert!(
                imported
                    .model
                    .graph
                    .nodes()
                    .values()
                    .all(|n| n.is_default_domain())
            );
            assert!(
                imported
                    .weights
                    .named_initializer("decoder.weight")
                    .is_none()
            );
            for (name, tensor) in &weights {
                let bound = imported.weights.named_initializer(name);
                if !masked && !name.starts_with("model.") {
                    assert!(bound.is_none());
                    continue;
                }
                let bound = bound.unwrap_or_else(|| panic!("missing {name}"));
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
            let ids = Tensor::from_i64(&[1, IDS.len()], &IDS).unwrap();
            let keep = Tensor::from_i64(&[1, IDS.len()], &KEEP).unwrap();
            for optimization in ["none", "all"] {
                let mut session = InferenceSession::builder()
                    .model_graph(imported.model.graph.clone(), imported.weights.clone())
                    .device(DevicePreference::Cpu)
                    .option("optimization", optimization)
                    .build()
                    .unwrap();
                let output = session
                    .run(&[("input_ids", &ids), ("attention_mask", &keep)])
                    .unwrap();
                let [output] = output.as_slice() else {
                    panic!("expected one ModernBERT output")
                };
                assert_eq!(output.shape, [1, IDS.len(), width]);
                let actual = output.to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{}[{i}]: Native={a} scalar={b}",
                        imported.model.output_name
                    );
                }
            }
        }
    }
}

#[test]
fn modernbert_task_heads_preserve_normalized_transform_and_pooling_order() {
    let mask = [0, 2, 1, 1, 0];
    let ids = Tensor::from_i64(&[1, IDS.len()], &IDS).unwrap();
    let keep = Tensor::from_i64(&[1, IDS.len()], &mask).unwrap();
    for (class, pooling, labels, bias) in [
        ("ModernBertForSequenceClassification", "cls", 3, false),
        ("ModernBertForSequenceClassification", "mean", 3, true),
        ("ModernBertForTokenClassification", "mean", 3, true),
        ("ModernBertForQuestionAnswering", "cls", 2, false),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut weights = fixture(bias);
        weights.remove("decoder.bias");
        weights.insert(
            "classifier.weight".into(),
            SourceTensor {
                shape: vec![labels, HIDDEN],
                values: (0..labels * HIDDEN)
                    .map(|i| (i * 13 % 29) as f32 * 0.084 - 0.86)
                    .collect(),
            },
        );
        weights.insert(
            "classifier.bias".into(),
            SourceTensor {
                shape: vec![labels],
                values: (0..labels).map(|i| i as f32 * 0.23 - 0.14).collect(),
            },
        );
        let cfg = json!({
            "model_type":"modernbert", "architectures":[class], "num_labels":labels,
            "hidden_size":HIDDEN, "num_attention_heads":HEADS, "intermediate_size":FF,
            "num_hidden_layers":BASES.len(), "vocab_size":VOCAB, "max_position_embeddings":12,
            "local_attention":2, "norm_eps":EPS, "norm_bias":bias, "attention_bias":bias,
            "mlp_bias":bias, "classifier_bias":bias, "classifier_pooling":pooling,
            "global_attn_every_n_layers":2, "global_rope_theta":BASES[0], "local_rope_theta":BASES[1],
            "torch_dtype":"float32", "reference_compile":false, "unpad_no_grad":false,
        });
        write_mapped_checkpoint(root.path(), &weights, &cfg, |n| Some(n.into()), &[]);
        let import = match class {
            "ModernBertForSequenceClassification" => import_sequence_classification_checkpoint,
            "ModernBertForTokenClassification" => import_token_classification_checkpoint,
            _ => import_question_answering_checkpoint,
        };
        let sequence = class == "ModernBertForSequenceClassification";
        let span = class == "ModernBertForQuestionAnswering";
        let imported = import(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
        let features =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(features.model.output_name, "hidden_states");
        assert_eq!(imported.model.graph.opset_import(""), Some(29));
        assert!(
            imported
                .model
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        for (role, data) in weights
            .iter()
            .filter(|(n, _)| n.starts_with("head.") || n.starts_with("classifier."))
        {
            let bound = imported.weights.named_initializer(role).unwrap();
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
            assert!(features.weights.named_initializer(role).is_none());
        }

        let classify = |x: &[f32]| {
            let x: Vec<_> = linear(&weights, "head.dense", x)
                .into_iter()
                .map(gelu_exact)
                .collect();
            linear(&weights, "classifier", &norm(&weights, "head.norm", &x))
        };
        let (hidden, _) = reference(&weights, &mask);
        let averaged = || {
            (0..HIDDEN)
                .map(|i| {
                    hidden
                        .chunks_exact(HIDDEN)
                        .zip(mask)
                        .map(|(row, m)| row[i] * m as f32)
                        .sum::<f32>()
                        / mask.into_iter().sum::<i64>() as f32
                })
                .collect::<Vec<_>>()
        };
        let (shape, expected) = if sequence {
            let mean = averaged();
            let cls = classify(&hidden[..HIDDEN]);
            let weighted_mean = classify(&mean);
            assert!(
                cls.iter()
                    .zip(&weighted_mean)
                    .any(|(a, b)| (a - b).abs() > 0.01)
            );
            (
                vec![1, labels],
                vec![if pooling == "mean" {
                    weighted_mean
                } else {
                    cls
                }],
            )
        } else {
            let rows: Vec<_> = hidden.chunks_exact(HIDDEN).map(classify).collect();
            if span {
                (
                    vec![1, IDS.len()],
                    (0..2)
                        .map(|i| rows.iter().map(|row| row[i]).collect())
                        .collect(),
                )
            } else {
                (
                    vec![1, IDS.len(), labels],
                    vec![rows.into_iter().flatten().collect()],
                )
            }
        };
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.model.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let names: &[&str] = if span {
                &["start_logits", "end_logits"]
            } else {
                &["logits"]
            };
            assert!(
                session
                    .outputs()
                    .iter()
                    .map(|p| p.name.as_str())
                    .eq(names.iter().copied())
            );
            let outputs = session
                .run(&[("input_ids", &ids), ("attention_mask", &keep)])
                .unwrap();
            assert_eq!(outputs.len(), expected.len());
            for (output, expected) in outputs.iter().zip(&expected) {
                assert_eq!(output.shape, shape);
                let actual = output.to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{class} {pooling} {optimization}[{i}]: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}
