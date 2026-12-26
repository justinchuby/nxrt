use super::{Admission, SourceTensor, near, reject, session, write_checkpoint, write_config};
use nxrt_ir::{Attribute, DataType};
use nxrt_session::Tensor;
use onnx_transformers_importer::{ImportOptions, ImportedCheckpoint, import_checkpoint};
use serde_json::{Value, json};
use std::{collections::BTreeMap, num::NonZeroUsize, sync::Arc};

pub(super) const HIDDEN: usize = 6;
pub(super) const INNER: usize = 7;
pub(super) const HEADS: usize = 2;
pub(super) const WIDTH: usize = HIDDEN / HEADS;
pub(super) const LAYERS: usize = 2;
pub(super) const VOCAB: usize = 8;
pub(super) const CONTEXT: usize = 10;
const EPS: f32 = 1e-5;
pub(super) const IDS: [i64; 5] = [2, 5, 1, 2, 6];
pub(super) const POSITIONS: [i64; 5] = [1, 3, 4, 5, 6];

type Weights = BTreeMap<String, Vec<f32>>;

fn config() -> Value {
    json!({
        "model_type":"gpt2", "architectures":["GPT2LMHeadModel"],
        "n_embd":HIDDEN, "n_inner":INNER, "n_head":HEADS, "n_layer":LAYERS,
        "n_positions":CONTEXT, "n_ctx":CONTEXT, "vocab_size":VOCAB,
        "activation_function":"gelu_new", "layer_norm_epsilon":EPS, "dtype":"float32"
    })
}

pub(super) fn fixture(prefix: &str, tied: bool, kv_heads: usize) -> (Weights, Vec<SourceTensor>) {
    fixture_with_inner(prefix, tied, kv_heads, INNER)
}

fn fixture_with_inner(
    prefix: &str,
    tied: bool,
    kv_heads: usize,
    inner: usize,
) -> (Weights, Vec<SourceTensor>) {
    let mut weights = Weights::new();
    let mut tensors = Vec::new();
    let mut seed = 0xa39e98bdu32;
    let mut write = |name: String, shape: &[usize], values: Option<Vec<f32>>| {
        let values = values.unwrap_or_else(|| {
            (0..shape.iter().product())
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as f32 * (0.75 / 255.) - 0.375
                })
                .collect()
        });
        tensors.push(SourceTensor {
            name: if name == "lm_head.weight" {
                name.clone()
            } else {
                format!("{prefix}{name}")
            },
            shape: shape.to_vec(),
            bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            dtype: "F32",
        });
        weights.insert(name, values);
    };
    write("wte.weight".into(), &[VOCAB, HIDDEN], None);
    write("wpe.weight".into(), &[CONTEXT, HIDDEN], None);
    if !tied {
        write("lm_head.weight".into(), &[VOCAB, HIDDEN], None);
    }
    for i in 0..LAYERS {
        let stem = format!("h.{i}");
        for norm in ["ln_1", "ln_2"] {
            write(
                format!("{stem}.{norm}.weight"),
                &[HIDDEN],
                Some(vec![1.; HIDDEN]),
            );
            write(format!("{stem}.{norm}.bias"), &[HIDDEN], None);
        }
        for (role, input, output) in [
            ("attn.c_attn", HIDDEN, HIDDEN + 2 * kv_heads * WIDTH),
            ("attn.c_proj", HIDDEN, HIDDEN),
            ("mlp.c_fc", HIDDEN, inner),
            ("mlp.c_proj", inner, HIDDEN),
        ] {
            write(format!("{stem}.{role}.weight"), &[input, output], None);
            write(format!("{stem}.{role}.bias"), &[output], None);
        }
        if prefix.is_empty() {
            let mask = (0..CONTEXT * CONTEXT)
                .map(|p| if p % CONTEXT <= p / CONTEXT { 1. } else { 0. })
                .collect();
            write(
                format!("{stem}.attn.bias"),
                &[1, 1, CONTEXT, CONTEXT],
                Some(mask),
            );
        }
    }
    write("ln_f.weight".into(), &[HIDDEN], Some(vec![1.; HIDDEN]));
    write("ln_f.bias".into(), &[HIDDEN], None);
    (weights, tensors)
}

fn norm(w: &Weights, role: &str, x: &[f32]) -> Vec<f32> {
    let mean = x.iter().sum::<f32>() / HIDDEN as f32;
    let denom = (x.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / HIDDEN as f32 + EPS).sqrt();
    let gain = &w[&format!("{role}.weight")];
    let bias = &w[&format!("{role}.bias")];
    x.iter()
        .enumerate()
        .map(|(i, x)| (x - mean) / denom * gain[i] + bias[i])
        .collect()
}

fn input_major(w: &Weights, role: &str, x: &[f32]) -> Vec<f32> {
    let bias = &w[&format!("{role}.bias")];
    let matrix = &w[&format!("{role}.weight")];
    (0..bias.len())
        .map(|n| {
            bias[n]
                + x.iter()
                    .enumerate()
                    .map(|(k, x)| x * matrix[k * bias.len() + n])
                    .sum::<f32>()
        })
        .collect()
}

fn reference(
    w: &Weights,
    ids: &[i64],
    positions: &[i64],
    tied: bool,
    scale: f32,
    windows: [Option<usize>; LAYERS],
    kv_heads: usize,
) -> BTreeMap<String, Vec<f32>> {
    reference_with_activation(w, ids, positions, tied, scale, (windows, kv_heads), |y| {
        0.5 * y * (1. + ((2. / std::f32::consts::PI).sqrt() * (y + 0.044715 * y.powi(3))).tanh())
    })
}

pub(super) fn reference_with_activation(
    w: &Weights,
    ids: &[i64],
    positions: &[i64],
    tied: bool,
    scale: f32,
    (windows, kv_heads): ([Option<usize>; LAYERS], usize),
    activate: impl Fn(f32) -> f32,
) -> BTreeMap<String, Vec<f32>> {
    reference_with_layout(
        w,
        ids,
        positions,
        tied,
        scale,
        (windows, kv_heads, NormLayout::PreResidual),
        activate,
    )
}

#[derive(Clone, Copy)]
enum NormLayout {
    PreResidual,
    PostResidual,
    EmbeddingAndPostResidualNorms,
}

fn reference_with_layout(
    w: &Weights,
    ids: &[i64],
    positions: &[i64],
    tied: bool,
    scale: f32,
    (windows, kv_heads, norms): ([Option<usize>; LAYERS], usize, NormLayout),
    activate: impl Fn(f32) -> f32,
) -> BTreeMap<String, Vec<f32>> {
    let kv_width = kv_heads * WIDTH;
    let post_norm = !matches!(norms, NormLayout::PreResidual);
    let mut x: Vec<Vec<f32>> = ids
        .iter()
        .zip(positions)
        .map(|(&id, &pos)| {
            let embedding: Vec<_> = (0..HIDDEN)
                .map(|d| {
                    w["wte.weight"][id as usize * HIDDEN + d]
                        + w["wpe.weight"][pos as usize * HIDDEN + d]
                })
                .collect();
            if matches!(norms, NormLayout::EmbeddingAndPostResidualNorms) {
                norm(w, "embedding_norm", &embedding)
            } else {
                embedding
            }
        })
        .collect();
    let mut out = BTreeMap::new();
    for (i, width) in windows.into_iter().enumerate() {
        let stem = format!("h.{i}");
        let qkv = x
            .iter()
            .map(|x| {
                let normalized;
                let input = if post_norm {
                    x
                } else {
                    normalized = norm(w, &format!("{stem}.ln_1"), x);
                    &normalized
                };
                input_major(w, &format!("{stem}.attn.c_attn"), input)
            })
            .collect::<Vec<_>>();
        for (role, field) in [("key", HIDDEN), ("value", HIDDEN + kv_width)] {
            out.insert(
                format!("present.{i}.{role}"),
                (0..kv_heads)
                    .flat_map(|h| {
                        let offset = field + h * WIDTH;
                        qkv.iter()
                            .flat_map(move |row| row[offset..offset + WIDTH].iter().copied())
                    })
                    .collect(),
            );
        }
        for t in 0..x.len() {
            let mut context = [0.; HIDDEN];
            for h in 0..HEADS {
                let off = h * WIDTH;
                let kv_off = h / (HEADS / kv_heads) * WIDTH;
                let first = width.map_or(0, |w| (t + 1).saturating_sub(w));
                let window = &qkv[first..=t];
                let scores: Vec<_> = window
                    .iter()
                    .map(|row| {
                        scale
                            * (0..WIDTH)
                                .map(|d| qkv[t][off + d] * row[HIDDEN + kv_off + d])
                                .sum::<f32>()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = scores.iter().map(|v| (v - max).exp()).sum();
                for d in 0..WIDTH {
                    context[off + d] = window
                        .iter()
                        .zip(&scores)
                        .map(|(row, s)| {
                            row[HIDDEN + kv_width + kv_off + d] * ((s - max).exp() / sum)
                        })
                        .sum();
                }
            }
            let attn = input_major(w, &format!("{stem}.attn.c_proj"), &context);
            x[t].iter_mut().zip(attn).for_each(|(a, b)| *a += b);
            let normalized;
            let input = if post_norm {
                x[t] = norm(w, &format!("{stem}.ln_1"), &x[t]);
                &x[t]
            } else {
                normalized = norm(w, &format!("{stem}.ln_2"), &x[t]);
                &normalized
            };
            let mut up = input_major(w, &format!("{stem}.mlp.c_fc"), input);
            up.iter_mut().for_each(|y| *y = activate(*y));
            let down = input_major(w, &format!("{stem}.mlp.c_proj"), &up);
            x[t].iter_mut().zip(down).for_each(|(a, b)| *a += b);
            if post_norm {
                x[t] = norm(w, &format!("{stem}.ln_2"), &x[t]);
            }
        }
    }
    let final_rows: Vec<_> = if post_norm {
        x
    } else {
        x.iter().map(|x| norm(w, "ln_f", x)).collect()
    };
    let head = if tied { "wte.weight" } else { "lm_head.weight" };
    out.insert(
        "logits".into(),
        final_rows
            .iter()
            .flat_map(|x| {
                w[head]
                    .chunks_exact(HIDDEN)
                    .enumerate()
                    .map(move |(n, row)| {
                        row.iter().zip(x).map(|(v, x)| v * x).sum::<f32>()
                            + w.get("lm_head.bias").map_or(0., |bias| bias[n])
                    })
            })
            .collect(),
    );
    out.insert(
        "last_hidden_state".into(),
        final_rows.into_iter().flatten().collect(),
    );
    out
}

#[test]
fn bert_generation_normalizes_summed_embeddings_and_preserves_cached_causal_outputs() {
    const WORDS: &str = "bert.embeddings.word_embeddings.weight";
    const HEAD_WEIGHT: &str = "lm_head.decoder.weight";
    const HEAD_BIAS: &str = "lm_head.decoder.bias";
    const ALIAS: &str = "lm_head.bias";
    const POSITION_IDS: &str = "bert.embeddings.position_ids";
    for (tied, bias_key) in [(true, ALIAS), (true, HEAD_BIAS), (false, HEAD_BIAS)] {
        let root = tempfile::tempdir().unwrap();
        let (mut oracle, _) = fixture("transformer.", tied, HEADS);
        oracle.insert(
            "embedding_norm.weight".into(),
            (0..HIDDEN).map(|d| 0.8 + d as f32 * 0.14).collect(),
        );
        oracle.insert(
            "embedding_norm.bias".into(),
            (0..HIDDEN).map(|d| 0.12 - d as f32 * 0.061).collect(),
        );
        oracle.insert(
            ALIAS.into(),
            (0..VOCAB).map(|n| 0.19 - n as f32 * 0.064).collect(),
        );
        let mut tensors = Vec::new();
        let mut add = |name: String, shape: &[usize], values: &[f32]| {
            tensors.push(SourceTensor {
                name,
                shape: shape.to_vec(),
                bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
                dtype: "F32",
            });
        };
        for (src, dst, shape) in [
            ("wte.weight", WORDS, vec![VOCAB, HIDDEN]),
            (
                "wpe.weight",
                "bert.embeddings.position_embeddings.weight",
                vec![CONTEXT, HIDDEN],
            ),
            (
                "embedding_norm.weight",
                "bert.embeddings.LayerNorm.weight",
                vec![HIDDEN],
            ),
            (
                "embedding_norm.bias",
                "bert.embeddings.LayerNorm.bias",
                vec![HIDDEN],
            ),
            (ALIAS, bias_key, vec![VOCAB]),
        ] {
            add(dst.into(), &shape, &oracle[src]);
        }
        if !tied {
            add(
                HEAD_WEIGHT.into(),
                &[VOCAB, HIDDEN],
                &oracle["lm_head.weight"],
            );
            add(ALIAS.into(), &[VOCAB], &[0.38; VOCAB]);
        }
        for i in 0..LAYERS {
            let dst = format!("bert.encoder.layer.{i}");
            let src = format!("h.{i}");
            for (field, name) in ["query", "key", "value"].into_iter().enumerate() {
                let offset = field * HIDDEN;
                let weights = &oracle[&format!("{src}.attn.c_attn.weight")];
                let rows: Vec<_> = (offset..offset + HIDDEN)
                    .flat_map(|out| (0..HIDDEN).map(move |d| weights[d * 3 * HIDDEN + out]))
                    .collect();
                add(
                    format!("{dst}.attention.self.{name}.weight"),
                    &[HIDDEN, HIDDEN],
                    &rows,
                );
                let biases = &oracle[&format!("{src}.attn.c_attn.bias")][offset..offset + HIDDEN];
                add(
                    format!("{dst}.attention.self.{name}.bias"),
                    &[HIDDEN],
                    biases,
                );
            }
            for (original, role, input, output) in [
                ("attn.c_proj", "attention.output.dense", HIDDEN, HIDDEN),
                ("mlp.c_fc", "intermediate.dense", HIDDEN, INNER),
                ("mlp.c_proj", "output.dense", INNER, HIDDEN),
            ] {
                let weights = &oracle[&format!("{src}.{original}.weight")];
                let rows: Vec<_> = (0..output)
                    .flat_map(|out| (0..input).map(move |d| weights[d * output + out]))
                    .collect();
                add(format!("{dst}.{role}.weight"), &[output, input], &rows);
                add(
                    format!("{dst}.{role}.bias"),
                    &[output],
                    &oracle[&format!("{src}.{original}.bias")],
                );
            }
            for (original, role) in [
                ("ln_1", "attention.output.LayerNorm"),
                ("ln_2", "output.LayerNorm"),
            ] {
                for suffix in ["weight", "bias"] {
                    add(
                        format!("{dst}.{role}.{suffix}"),
                        &[HIDDEN],
                        &oracle[&format!("{src}.{original}.{suffix}")],
                    );
                }
            }
        }
        tensors.push(SourceTensor {
            name: POSITION_IDS.into(),
            shape: vec![1, CONTEXT],
            bytes: (0..CONTEXT as i64).flat_map(i64::to_le_bytes).collect(),
            dtype: "I64",
        });
        let cfg = json!({
            "model_type":"bert-generation", "architectures":["BertGenerationDecoder"],
            "is_decoder":true, "tie_word_embeddings":tied, "dtype":"float32",
            "hidden_size":HIDDEN, "intermediate_size":INNER, "num_attention_heads":HEADS,
            "num_hidden_layers":LAYERS, "vocab_size":VOCAB, "max_position_embeddings":CONTEXT,
            "layer_norm_eps":EPS, "hidden_act":"relu"
        });
        let windows = write_checkpoint(root.path(), &cfg, &tensors, !tied);
        let imported = import_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let graph = &imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|n| n.is_default_domain()));
        let feedback = nxrt_mobius::component::ComponentArtifact::from_parts(
            graph.clone(),
            imported.model.decoder.state_groups.clone(),
        )
        .kv_feedback()
        .unwrap();
        assert_eq!(feedback.len(), LAYERS);
        for (i, pair) in feedback.iter().enumerate() {
            assert_eq!(pair.capacity.get(), CONTEXT);
            for (lane, role) in ["key", "value"].into_iter().enumerate() {
                assert_eq!(
                    graph.value(pair.past[lane]).name.as_deref(),
                    Some(format!("past_key_values.{i}.{role}").as_str())
                );
                assert_eq!(
                    graph.value(pair.present.unwrap()[lane]).name.as_deref(),
                    Some(format!("present.{i}.{role}").as_str())
                );
            }
        }
        for tensor in &tensors {
            let bound = imported.weights.named_initializer(&tensor.name);
            if tensor.name == POSITION_IDS || (!tied && tensor.name == ALIAS) {
                assert!(
                    bound.is_none(),
                    "unused tensor {:?} must not be mapped",
                    tensor.name
                );
            } else {
                let bound = bound.unwrap_or_else(|| panic!("missing {}", tensor.name));
                assert_eq!(bound.weight().dims(), tensor.shape);
                assert_eq!(
                    imported.weights.bytes(bound.weight()).unwrap(),
                    tensor.bytes
                );
                let (_, offset, len) = imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .unwrap();
                assert_eq!((offset, len), (windows[&tensor.name].1, tensor.bytes.len()));
            }
        }
        let expected = reference_with_layout(
            &oracle,
            &IDS,
            &POSITIONS,
            tied,
            1. / (WIDTH as f32).sqrt(),
            (
                [None; LAYERS],
                HEADS,
                NormLayout::EmbeddingAndPostResidualNorms,
            ),
            |x| x.max(0.),
        );
        assert_trace(imported, &expected, HEADS);

        if tied && bias_key == ALIAS {
            tensors.push(SourceTensor {
                name: HEAD_BIAS.into(),
                shape: vec![VOCAB],
                bytes: vec![0; VOCAB * 4],
                dtype: "F32",
            });
            write_checkpoint(root.path(), &cfg, &tensors, false);
            reject(root.path(), "tied decoder bias keys");
        }
    }
}

#[test]
fn bert_generation_causal_import_rejects_noncausal_and_cross_attention_profiles() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type":"bert-generation", "architectures":["BertGenerationDecoder"],
        "is_decoder":false, "hidden_size":HIDDEN, "intermediate_size":INNER,
        "num_attention_heads":HEADS, "num_hidden_layers":LAYERS,
        "vocab_size":VOCAB, "max_position_embeddings":CONTEXT, "dtype":"float32"
    });
    write_config(root.path(), &cfg);
    reject(
        root.path(),
        "requires is_decoder=true and no cross-attention",
    );
    cfg["is_decoder"] = json!(true);
    cfg["add_cross_attention"] = json!(true);
    write_config(root.path(), &cfg);
    reject(
        root.path(),
        "paired encoder-decoder checkpoints need a separate graph",
    );
}

#[test]
fn openai_gpt_keeps_original_conv1d_and_post_residual_norms_during_cached_decode() {
    for (prefix, tied) in [("", true), ("transformer.", false)] {
        let root = tempfile::tempdir().unwrap();
        let (w, mut tensors) = fixture_with_inner(prefix, tied, HEADS, 4 * HIDDEN);
        tensors.retain(|t| !t.name.starts_with(&format!("{prefix}ln_f.")));
        for tensor in &mut tensors {
            if tensor.name == format!("{prefix}wte.weight") {
                tensor.name = format!("{prefix}tokens_embed.weight");
            } else if tensor.name == format!("{prefix}wpe.weight") {
                tensor.name = format!("{prefix}positions_embed.weight");
            }
        }
        let mut cfg = json!({
            "model_type":"openai-gpt", "architectures":["OpenAIGPTLMHeadModel"],
            "n_embd":HIDDEN, "n_head":HEADS, "n_layer":LAYERS, "n_positions":CONTEXT, "n_ctx":CONTEXT,
            "n_special":0, "predict_special_tokens":true, "afn":"gelu", "layer_norm_epsilon":EPS,
            "vocab_size":VOCAB, "tie_word_embeddings":tied, "dtype":"float32",
        });
        write_checkpoint(root.path(), &cfg, &tensors, !tied);
        let imported = import_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let graph = &imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain() && n.op_type != "RotaryEmbedding")
        );
        let layernorm = graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "LayerNormalization")
            .count();
        assert_eq!(
            layernorm,
            2 * LAYERS,
            "only the two residual norms per layer are allowed"
        );
        for tensor in &tensors {
            let bound = imported.weights.named_initializer(&tensor.name);
            if tensor.name.ends_with(".attn.bias") {
                assert!(bound.is_none());
            } else {
                let bound = bound.unwrap_or_else(|| panic!("missing {}", tensor.name));
                assert_eq!(bound.weight().dims(), tensor.shape);
                assert_eq!(
                    imported.weights.bytes(bound.weight()).unwrap(),
                    tensor.bytes
                );
                assert!(
                    imported
                        .weights
                        .external_mmap_provenance(bound.weight())
                        .is_some()
                );
            }
        }
        let expected = reference_with_layout(
            &w,
            &IDS,
            &POSITIONS,
            tied,
            1. / (WIDTH as f32).sqrt(),
            ([None; LAYERS], HEADS, NormLayout::PostResidual),
            |y| {
                0.5 * y
                    * (1.
                        + ((2. / std::f32::consts::PI).sqrt() * (y + 0.044715 * y.powi(3))).tanh())
            },
        );
        assert_trace(imported, &expected, HEADS);
        cfg["n_special"] = json!(1);
        write_config(root.path(), &cfg);
        reject(root.path(), "n_special");
    }
}

#[test]
fn gpt2_uses_original_conv1d_axes_and_learned_positions_with_cached_decode() {
    for (prefix, tied) in [("", true), ("transformer.", false)] {
        let root = tempfile::tempdir().unwrap();
        let (w, tensors) = fixture(prefix, tied, HEADS);
        let mut config = config();
        config["tie_word_embeddings"] = json!(tied);
        config["scale_attn_weights"] = json!(tied);
        let windows = write_checkpoint(root.path(), &config, &tensors, !tied);
        let imported = import_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions {
                context_limit: NonZeroUsize::new(8),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let graph = &imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, n)| n.is_default_domain() && n.op_type != "RotaryEmbedding")
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, n)| {
                    n.op_type == "Gemm"
                        && n.attr("transB").and_then(Attribute::as_int).unwrap_or(0) == 0
                })
                .count(),
            4 * LAYERS
        );
        let position = format!("{prefix}wpe.weight");
        assert!(
            imported
                .model
                .source_bindings
                .iter()
                .any(|b| b.name == position && b.storage_shape == [CONTEXT, HIDDEN])
        );
        for tensor in &tensors {
            let bound = imported.weights.named_initializer(&tensor.name);
            if tensor.name.ends_with(".attn.bias") {
                assert!(bound.is_none());
                continue;
            }
            let bound = bound.unwrap_or_else(|| panic!("missing {}", tensor.name));
            let weight = bound.weight();
            assert_eq!(weight.dims(), tensor.shape);
            assert_eq!(imported.weights.bytes(weight).unwrap(), tensor.bytes);
            let (_, offset, len) = imported.weights.external_mmap_provenance(weight).unwrap();
            assert_eq!((offset, len), (windows[&tensor.name].1, tensor.bytes.len()));
        }
        let scale = if tied { 1. / (WIDTH as f32).sqrt() } else { 1. };
        let expected = reference(&w, &IDS, &POSITIONS, tied, scale, [None; LAYERS], HEADS);
        let different_pos = reference(
            &w,
            &IDS,
            &[0, 1, 2, 3, 4],
            tied,
            scale,
            [None; LAYERS],
            HEADS,
        );
        assert!(
            expected["logits"]
                .iter()
                .zip(&different_pos["logits"])
                .any(|(a, b)| (a - b).abs() > 0.01)
        );
        assert_trace(imported, &expected, HEADS);
    }
}

#[test]
fn gpt2_rejects_transposed_storage_and_unsupported_attention_modes() {
    let root = tempfile::tempdir().unwrap();
    let (_, mut tensors) = fixture("", true, HEADS);
    let mut config = config();
    let weight = tensors
        .iter_mut()
        .find(|t| t.name == "h.0.attn.c_attn.weight")
        .unwrap();
    weight.shape.swap(0, 1);
    write_checkpoint(root.path(), &config, &tensors, false);
    reject(root.path(), "h.0.attn.c_attn.weight");
    config["scale_attn_by_inverse_layer_idx"] = json!(true);
    write_config(root.path(), &config);
    reject(root.path(), "scale_attn_by_inverse_layer_idx=true");
}

pub(super) fn assert_trace(
    imported: ImportedCheckpoint,
    expected: &BTreeMap<String, Vec<f32>>,
    kv_heads: usize,
) {
    for optimization in ["none", "all"] {
        let mut sess = session(
            imported.model.graph.clone(),
            imported.weights.clone(),
            optimization,
        );
        let names: Vec<_> = sess.outputs().iter().map(|p| p.name.clone()).collect();
        let mut past = BTreeMap::new();
        for i in 0..LAYERS {
            for role in ["key", "value"] {
                past.insert(
                    format!("past_key_values.{i}.{role}"),
                    Tensor::zeros(DataType::Float32, vec![1, kv_heads, 0, WIDTH]).unwrap(),
                );
            }
        }
        for (start, end) in [(0, 3), (3, 4), (4, 5)] {
            let input = Tensor::from_i64(&[1, end - start], &IDS[start..end]).unwrap();
            let positions = Tensor::from_i64(&[1, end - start], &POSITIONS[start..end]).unwrap();
            let mut feeds = vec![("input_ids", &input), ("position_ids", &positions)];
            feeds.extend(past.iter().map(|(key, value)| (key.as_str(), value)));
            let outputs = sess.run(&feeds).unwrap();
            assert_eq!(outputs.len(), 2 + 2 * LAYERS);
            for (name, tensor) in names.iter().zip(outputs) {
                let actual = tensor.to_vec_f32();
                if name.starts_with("present.") {
                    let prefix: Vec<_> = expected[name]
                        .chunks_exact(IDS.len() * WIDTH)
                        .flat_map(|head| head[..end * WIDTH].iter().copied())
                        .collect();
                    assert_eq!(tensor.shape, [1, kv_heads, end, WIDTH], "{name}");
                    near(&actual, &prefix, name);
                    past.insert(name.replacen("present.", "past_key_values.", 1), tensor);
                } else {
                    let width = if name == "logits" { VOCAB } else { HIDDEN };
                    assert_eq!(tensor.shape, [1, end - start, width]);
                    near(&actual, &expected[name][start * width..end * width], name);
                }
            }
        }
    }
}

fn neo_config() -> Value {
    json!({
        "model_type":"gpt_neo", "architectures":["GPTNeoForCausalLM"],
        "hidden_size":HIDDEN, "intermediate_size":INNER, "num_heads":HEADS, "num_layers":LAYERS,
        "max_position_embeddings":CONTEXT, "vocab_size":VOCAB, "layer_norm_epsilon":EPS, "dtype":"float32",
        "attention_types":[[["global", "local"], 1]], "attention_layers":["global", "local"],
        "window_size":2
    })
}

#[test]
fn gpt_neo_keeps_unscaled_attention_and_replays_its_local_cache() {
    let root = tempfile::tempdir().unwrap();
    let (mut oracle, mut tensors) = fixture("transformer.", true, HEADS);
    for i in 0..LAYERS {
        let stem = format!("h.{i}");
        let fused = format!("{stem}.attn.c_attn.weight");
        let name = format!("transformer.{fused}");
        let bias = format!("{stem}.attn.c_attn.bias");
        tensors.retain(|t| t.name != name && t.name != format!("transformer.{bias}"));
        oracle.get_mut(&bias).unwrap().fill(0.);
        // Generate the distinct source layout from the oracle's mathematical matrices.
        for (j, role) in ["q_proj", "k_proj", "v_proj"].iter().enumerate() {
            let matrix = &oracle[&fused];
            let vals = (0..HIDDEN).flat_map(|output| {
                (0..HIDDEN).map(move |input| matrix[input * (3 * HIDDEN) + j * HIDDEN + output])
            });
            tensors.push(SourceTensor {
                name: format!("transformer.{stem}.attn.attention.{role}.weight"),
                shape: vec![HIDDEN, HIDDEN],
                dtype: "F32",
                bytes: vals.flat_map(|v| v.to_le_bytes()).collect(),
            });
        }
        for (role, source_role) in [
            ("attn.c_proj", "attn.attention.out_proj"),
            ("mlp.c_fc", "mlp.c_fc"),
            ("mlp.c_proj", "mlp.c_proj"),
        ] {
            let key = format!("{stem}.{role}.weight");
            let tensor = tensors
                .iter_mut()
                .find(|t| t.name == format!("transformer.{key}"))
                .unwrap();
            let (inputs, outputs) = (tensor.shape[0], tensor.shape[1]);
            let matrix = &oracle[&key];
            tensor.shape.swap(0, 1);
            tensor.name = format!("transformer.{stem}.{source_role}.weight");
            tensor.bytes = (0..outputs)
                .flat_map(|output| (0..inputs).map(move |input| matrix[input * outputs + output]))
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let bias = tensors
                .iter_mut()
                .find(|t| t.name == format!("transformer.{stem}.{role}.bias"))
                .unwrap();
            bias.name = format!("transformer.{stem}.{source_role}.bias");
        }
        tensors.push(SourceTensor {
            name: format!("transformer.{stem}.attn.attention.masked_bias"),
            shape: vec![],
            dtype: "F32",
            bytes: (-1e9f32).to_le_bytes().to_vec(),
        });
        tensors.push(SourceTensor {
            name: format!("transformer.{stem}.attn.attention.bias"),
            shape: vec![1, 1, CONTEXT, CONTEXT],
            dtype: "U8",
            bytes: (0..CONTEXT * CONTEXT)
                .map(|p| {
                    let (q, k) = (p / CONTEXT, p % CONTEXT);
                    u8::from(k <= q && (i == 0 || q - k < 2))
                })
                .collect(),
        });
    }
    write_checkpoint(root.path(), &neo_config(), &tensors, false);
    let imported = import_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let graph = &imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(
        graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain() && n.op_type != "RotaryEmbedding")
    );
    let windows: Vec<_> = graph
        .nodes()
        .iter()
        .filter(|(_, n)| n.op_type == "Attention")
        .map(|(_, n)| n.attr("left_window_size").and_then(Attribute::as_int))
        .collect();
    assert_eq!(windows, [None, Some(1)]);
    for tensor in &tensors {
        let bound = imported.weights.named_initializer(&tensor.name);
        if tensor.name.ends_with(".masked_bias") || tensor.name.ends_with(".attention.bias") {
            assert!(bound.is_none());
            continue;
        }
        let bound = bound.unwrap();
        let weight = bound.weight();
        assert_eq!(imported.weights.bytes(weight).unwrap(), tensor.bytes);
        assert!(imported.weights.external_mmap_provenance(weight).is_some());
    }
    let windows = [None, Some(2)];
    let expected = reference(&oracle, &IDS, &POSITIONS, true, 1., windows, HEADS);
    let all_global = reference(&oracle, &IDS, &POSITIONS, true, 1., [None; LAYERS], HEADS);
    let scaled = reference(
        &oracle,
        &IDS,
        &POSITIONS,
        true,
        1. / (WIDTH as f32).sqrt(),
        windows,
        HEADS,
    );
    for wrong in [all_global, scaled] {
        assert!(
            expected["logits"]
                .iter()
                .zip(&wrong["logits"])
                .any(|(a, b)| (a - b).abs() > 0.001)
        );
    }
    assert_trace(imported, &expected, HEADS);
}

#[test]
fn gpt_neo_rejects_conflicting_or_unbounded_schedules() {
    let root = tempfile::tempdir().unwrap();
    for (key, value, message) in [
        (
            "attention_layers",
            json!(["local", "global"]),
            "attention_layers disagrees",
        ),
        (
            "attention_types",
            json!([[["global"], usize::MAX]]),
            "empty or oversized repetition",
        ),
        ("window_size", json!(0), "window_size=0 must be positive"),
    ] {
        let mut config = neo_config();
        config[key] = value;
        write_config(root.path(), &config);
        reject(root.path(), message);
    }
}

#[test]
fn bigcode_preserves_contiguous_mqa_and_grouped_mha_checkpoint_rows() {
    for (multi_query, tied) in [(true, true), (false, false)] {
        let root = tempfile::tempdir().unwrap();
        let kv_heads = if multi_query { 1 } else { HEADS };
        let (oracle, mut tensors) = fixture("transformer.", tied, kv_heads);
        for tensor in &mut tensors {
            let key = tensor
                .name
                .strip_prefix("transformer.")
                .unwrap_or(&tensor.name);
            if [
                ".attn.c_attn.weight",
                ".attn.c_proj.weight",
                ".mlp.c_fc.weight",
                ".mlp.c_proj.weight",
            ]
            .iter()
            .any(|suffix| key.ends_with(suffix))
            {
                let (inputs, outputs) = (tensor.shape[0], tensor.shape[1]);
                let matrix = &oracle[key];
                let order = |row| {
                    if multi_query || !key.ends_with(".attn.c_attn.weight") {
                        row
                    } else {
                        grouped_to_contiguous_row(row)
                    }
                };
                tensor.shape.swap(0, 1);
                tensor.bytes = (0..outputs)
                    .flat_map(|row| (0..inputs).map(move |col| matrix[col * outputs + order(row)]))
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
            } else if !multi_query && key.ends_with(".attn.c_attn.bias") {
                tensor.bytes = (0..3 * HIDDEN)
                    .map(|row| oracle[key][grouped_to_contiguous_row(row)])
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
            }
        }
        let mut config = config();
        config["model_type"] = json!("gpt_bigcode");
        config["architectures"] = json!(["GPTBigCodeForCausalLM"]);
        config["multi_query"] = json!(multi_query);
        config["num_key_value_heads"] = json!(kv_heads);
        config["tie_word_embeddings"] = json!(tied);
        config["runner_max_sequence_length"] = Value::Null;
        config["attention_softmax_in_fp32"] = json!(true);
        config["scale_attention_softmax_in_fp32"] = json!(true);
        let windows = write_checkpoint(root.path(), &config, &tensors, !tied);
        let admission = Arc::new(Admission::default());
        let imported = super::import(root.path(), admission.clone());
        super::assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if tied { 1 } else { 2 },
            tied,
        );
        let graph = &imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, n)| n.is_default_domain() && n.op_type != "RotaryEmbedding")
        );
        let actual: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "Attention")
            .map(|(_, n)| n.attr("kv_num_heads").and_then(Attribute::as_int))
            .collect();
        assert_eq!(actual, vec![Some(kv_heads as i64); LAYERS]);
        let expected = reference(
            &oracle,
            &IDS,
            &POSITIONS,
            tied,
            1. / (WIDTH as f32).sqrt(),
            [None; LAYERS],
            kv_heads,
        );
        assert_trace(imported, &expected, kv_heads);
        config["num_key_value_heads"] = json!(kv_heads + 1);
        write_config(root.path(), &config);
        reject(root.path(), "num_key_value_heads");
    }
}

fn grouped_to_contiguous_row(row: usize) -> usize {
    let (head, within_head) = (row / (3 * WIDTH), row % (3 * WIDTH));
    let (role, feature) = (within_head / WIDTH, within_head % WIDTH);
    role * HIDDEN + head * WIDTH + feature
}
