use super::{
    Admission, EPSILON, HIDDEN, INTERMEDIATE, POSITIONS, SourceTensor, VOCAB, Weights, add,
    albert::check_native, gelu_exact, linear, norm, write_mapped_checkpoint,
};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_sequence_classification_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

const WORDS: &str = "embeddings.word_embeddings.weight";
const TYPES: &str = "embeddings.token_type_embeddings.weight";
const ATTN: &str = "layers.0.self_attn";
const MLP: &str = "layers.0.mlp";
const ATTN_NORM: &str = "layers.0.post_attention_layernorm";
const MLP_NORM: &str = "layers.0.post_mlp_layernorm";
const IDS: [i64; 4] = [3, 1, 0, 4];
const SEGMENTS: [i64; 4] = [0, 1, 1, 0];
const KEEP: [i64; 4] = [1, 0, 1, 1];
const BASE: f32 = 49.;

#[derive(Clone, Copy)]
enum Family {
    Gte,
    Jina,
    Nomic,
}

impl Family {
    fn identity(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Gte => ("gte", "Gte", "gte"),
            Self::Jina => ("jina_embeddings_v3", "JinaEmbeddingsV3", "roberta"),
            Self::Nomic => ("nomic_bert", "NomicBert", "nomic_bert"),
        }
    }

    fn classifier(self) -> (&'static str, &'static str) {
        match self {
            Self::Jina => ("classifier.dense", "classifier.out_proj"),
            _ => ("pooler.dense", "classifier"),
        }
    }
}

fn fixture(family: Family) -> Weights {
    let mut weights = Weights::new();
    let mut state = 0xafea_9186u32;
    let mut put = |name: String, shape: &[usize], unit: bool| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as f32 * (0.92 / 255.) - 0.46 + if unit { 1. } else { 0. }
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
    put(WORDS.into(), &[VOCAB, HIDDEN], false);
    put(TYPES.into(), &[2, HIDDEN], false);
    for role in ["embeddings.LayerNorm", ATTN_NORM, MLP_NORM] {
        put(format!("{role}.weight"), &[HIDDEN], true);
        put(format!("{role}.bias"), &[HIDDEN], false);
    }
    let mut project = |role: &str, out, width, bias| {
        put(format!("{role}.weight"), &[out, width], false);
        if bias {
            put(format!("{role}.bias"), &[out], false);
        }
    };
    for role in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        project(
            &format!("{ATTN}.{role}"),
            HIDDEN,
            HIDDEN,
            !matches!(family, Family::Nomic),
        );
    }
    match family {
        Family::Jina => {
            project(&format!("{MLP}.fc1"), INTERMEDIATE, HIDDEN, true);
            project(&format!("{MLP}.fc2"), HIDDEN, INTERMEDIATE, true);
        }
        _ => {
            project(&format!("{MLP}.gate_proj"), INTERMEDIATE, HIDDEN, false);
            project(&format!("{MLP}.up_proj"), INTERMEDIATE, HIDDEN, false);
            project(
                &format!("{MLP}.down_proj"),
                HIDDEN,
                INTERMEDIATE,
                matches!(family, Family::Gte),
            );
        }
    }
    let (hidden, out) = family.classifier();
    project(hidden, HIDDEN, HIDDEN, true);
    project(out, 3, HIDDEN, true);
    weights
}

fn fused_fixture(family: Family) -> (Weights, String) {
    let mut weights = fixture(family);
    let (root, qkv, o, attn_norm, ffn_norm) = match family {
        Family::Gte => (
            "encoder.layer.0",
            "attention.qkv_proj",
            "attention.o_proj",
            "attn_ln",
            "mlp_ln",
        ),
        Family::Jina => (
            "encoder.layers.0",
            "mixer.Wqkv",
            "mixer.out_proj",
            "norm1",
            "norm2",
        ),
        Family::Nomic => (
            "encoder.layers.0",
            "attn.Wqkv",
            "attn.out_proj",
            "norm1",
            "norm2",
        ),
    };
    let mut pack = |from: &[&str], name: String| {
        let parts: Vec<_> = from
            .iter()
            .map(|stem| weights.remove(*stem).unwrap())
            .collect();
        let mut shape = parts[0].shape.clone();
        shape[0] *= parts.len();
        weights.insert(
            name,
            SourceTensor {
                shape,
                values: parts.into_iter().flat_map(|x| x.values).collect(),
            },
        );
    };
    pack(
        &[
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight",
        ],
        format!("{root}.{qkv}.weight"),
    );
    if !matches!(family, Family::Nomic) {
        pack(
            &[
                "layers.0.self_attn.q_proj.bias",
                "layers.0.self_attn.k_proj.bias",
                "layers.0.self_attn.v_proj.bias",
            ],
            format!("{root}.{qkv}.bias"),
        );
    }
    if matches!(family, Family::Gte) {
        pack(
            &[
                "layers.0.mlp.up_proj.weight",
                "layers.0.mlp.gate_proj.weight",
            ],
            format!("{root}.mlp.up_gate_proj.weight"),
        );
    }
    let mut rename = |from: &str, to: &str| {
        for ext in ["weight", "bias"] {
            if let Some(tensor) = weights.remove(&format!("{from}.{ext}")) {
                weights.insert(format!("{to}.{ext}"), tensor);
            }
        }
    };
    rename("layers.0.self_attn.o_proj", &format!("{root}.{o}"));
    rename(ATTN_NORM, &format!("{root}.{attn_norm}"));
    rename(MLP_NORM, &format!("{root}.{ffn_norm}"));
    if !matches!(family, Family::Gte) {
        rename("embeddings.LayerNorm", "emb_ln");
    }
    for (from, to) in match family {
        Family::Gte => &[("down_proj", "down_proj")][..],
        Family::Jina => &[("fc1", "fc1"), ("fc2", "fc2")],
        Family::Nomic => &[
            ("up_proj", "fc11"),
            ("gate_proj", "fc12"),
            ("down_proj", "fc2"),
        ],
    } {
        rename(&format!("{MLP}.{from}"), &format!("{root}.mlp.{to}"));
    }
    (weights, format!("{root}.{qkv}.weight"))
}

fn project(w: &Weights, role: &str, x: &[f32]) -> Vec<f32> {
    if w.contains_key(&format!("{role}.bias")) {
        return linear(w, role, x);
    }
    w[&format!("{role}.weight")]
        .values
        .chunks_exact(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn rotate(x: &mut [f32], row: usize, factor: f32) {
    let (left, right) = x.split_at_mut(HIDDEN / 2);
    for (band, (real, imaginary)) in left.iter_mut().zip(right).enumerate() {
        let (s, c) =
            (row as f32 / (factor * BASE.powf(2. * band as f32 / HIDDEN as f32))).sin_cos();
        (*real, *imaginary) = (*real * c - *imaginary * s, *imaginary * c + *real * s);
    }
}

fn reference(w: &Weights, family: Family, factor: f32) -> Vec<Vec<f32>> {
    let embed = |role: &str, row: i64| &w[role].values[row as usize * HIDDEN..][..HIDDEN];
    let x: Vec<_> = IDS
        .into_iter()
        .zip(SEGMENTS)
        .map(|(token, segment)| {
            norm(
                w,
                "embeddings.LayerNorm",
                &add(embed(WORDS, token), embed(TYPES, segment)),
                EPSILON,
            )
        })
        .collect();
    let qkv = |role: &str, rotated| {
        x.iter()
            .enumerate()
            .map(|(i, row)| {
                let mut y = project(w, &format!("{ATTN}.{role}"), row);
                if rotated {
                    rotate(&mut y, i, factor);
                }
                y
            })
            .collect::<Vec<_>>()
    };
    let (queries, keys, values) = (
        qkv("q_proj", true),
        qkv("k_proj", true),
        qkv("v_proj", false),
    );
    x.iter()
        .zip(&queries)
        .map(|(row, q)| {
            let scores: Vec<_> = keys
                .iter()
                .zip(KEEP)
                .map(|(k, keep)| {
                    if keep == 0 {
                        0.
                    } else {
                        (q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / (HIDDEN as f32).sqrt())
                            .exp()
                    }
                })
                .collect();
            let scale = scores.iter().sum::<f32>();
            let mut result = [0.; HIDDEN];
            for (&score, value) in scores.iter().zip(&values) {
                for (dst, v) in result.iter_mut().zip(value) {
                    *dst += score / scale * v;
                }
            }
            let residual = add(row, &project(w, &format!("{ATTN}.o_proj"), &result));
            let hidden = norm(w, ATTN_NORM, &residual, EPSILON);
            let ff = match family {
                Family::Jina => {
                    let up: Vec<_> = project(w, &format!("{MLP}.fc1"), &hidden)
                        .into_iter()
                        .map(gelu_exact)
                        .collect();
                    project(w, &format!("{MLP}.fc2"), &up)
                }
                _ => {
                    let gate = project(w, &format!("{MLP}.gate_proj"), &hidden);
                    let up = project(w, &format!("{MLP}.up_proj"), &hidden);
                    let activated: Vec<_> = gate
                        .into_iter()
                        .zip(up)
                        .map(|(g, u)| {
                            u * if matches!(family, Family::Nomic) {
                                g / (1. + (-g).exp())
                            } else {
                                gelu_exact(g)
                            }
                        })
                        .collect();
                    project(w, &format!("{MLP}.down_proj"), &activated)
                }
            };
            norm(w, MLP_NORM, &add(&hidden, &ff), EPSILON)
        })
        .collect()
}

#[test]
fn postnorm_rotary_features_and_classifiers_match_on_gte_jina_and_nomic() {
    for family in [Family::Gte, Family::Jina, Family::Nomic] {
        let (model, class, prefix) = family.identity();
        let original = fixture(family);
        let factor = if matches!(family, Family::Jina) {
            1.
        } else {
            2.5
        };
        let rope = if factor == 1. {
            json!({"rope_type":"default", "rope_theta":BASE})
        } else {
            json!({"rope_type":"linear", "rope_theta":BASE, "factor":factor})
        };
        let config = json!({
            "model_type":model, "dtype":"float32",
            "architectures":[format!("{class}ForSequenceClassification")],
            "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE,
            "num_hidden_layers":1, "num_attention_heads":1, "vocab_size":VOCAB,
            "max_position_embeddings":POSITIONS, "type_vocab_size":2, "num_labels":3,
            "layer_norm_eps":EPSILON, "rope_parameters":rope,
        });
        let hidden = reference(&original, family, factor);
        let (pool, out) = family.classifier();
        let pool: Vec<_> = linear(&original, pool, &hidden[0])
            .into_iter()
            .map(f32::tanh)
            .collect();
        let predicted = linear(&original, out, &pool);
        let flat: Vec<_> = hidden.into_iter().flatten().collect();
        let (fused, fused_qkv) = fused_fixture(family);
        for (storage, key) in [
            (&original, "layers.0.self_attn.q_proj.weight"),
            (&fused, fused_qkv.as_str()),
        ] {
            let root = tempfile::tempdir().unwrap();
            write_mapped_checkpoint(
                root.path(),
                storage,
                &config,
                |name| {
                    Some(if name.starts_with("classifier.") {
                        name.to_owned()
                    } else {
                        format!("{prefix}.{name}")
                    })
                },
                &[],
            );
            let features = import_encoder_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{model} {key}: {e:#}"));
            let classifier = import_sequence_classification_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{model} {key}: {e:#}"));
            assert!(
                features
                    .weights
                    .named_initializer(&format!("{out}.weight"))
                    .is_none()
            );
            let bound = classifier
                .weights
                .named_initializer(&format!("{prefix}.{key}"))
                .unwrap();
            let (_, _, bytes) = classifier
                .weights
                .external_mmap_provenance(bound.weight())
                .unwrap();
            assert_eq!(bytes, storage[key].values.len() * 4);
            check_native(
                &features,
                &IDS,
                &SEGMENTS,
                &KEEP,
                &[1, IDS.len(), HIDDEN],
                &flat,
            );
            check_native(&classifier, &IDS, &SEGMENTS, &KEEP, &[1, 3], &predicted);
        }
    }
}
