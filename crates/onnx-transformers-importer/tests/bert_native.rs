#[path = "support/cpu_for_test.rs"]
mod cpu_for_test;
#[allow(dead_code)]
#[path = "../../nxrt-mobius/tests/support/quality.rs"]
mod quality;

// Check the authored graph before either CPU optimization mode rewrites it.
#[track_caller]
fn checked_model(
    graph: nxrt_ir::Graph,
    weights: Arc<nxrt_loader::WeightStore>,
) -> nxrt_session::SessionBuilder {
    nxrt_session::InferenceSession::builder().model_graph(quality::checked(graph), weights)
}

use cpu_for_test::cpu_for_test;
use nxrt_ir::DataType;
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_session::Tensor;
use onnx_transformers_importer::{ImportOptions, import_checkpoint, import_encoder_checkpoint};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

#[path = "support/absolute_seq2seq_native.rs"]
mod absolute_seq2seq;
#[path = "support/albert_native.rs"]
mod albert;
#[path = "support/ast_native.rs"]
mod ast;
#[path = "support/audio_reference.rs"]
mod audio_reference;
#[path = "support/beit_native.rs"]
mod beit;
#[path = "support/bert_generation_native.rs"]
mod bert_generation;
#[path = "support/clip_classifier_native.rs"]
mod clip_classifier;
#[path = "support/clip_joint_native.rs"]
mod clip_joint;
#[path = "support/clip_text_native.rs"]
mod clip_text;
#[path = "support/convbert_native.rs"]
mod convbert;
#[path = "support/convnext_native.rs"]
mod convnext;
#[path = "support/dac_native.rs"]
mod dac;
#[path = "support/deberta_v2_native.rs"]
mod deberta_v2;
#[path = "support/decision_transformer_native.rs"]
mod decision_transformer;
#[path = "support/dinov2_native.rs"]
mod dinov2;
#[path = "support/dinov3_vit_native.rs"]
mod dinov3_vit;
#[path = "support/dpr_native.rs"]
mod dpr_native;
#[path = "support/efficientnet_native.rs"]
mod efficientnet;
#[path = "support/electra_native.rs"]
mod electra;
#[path = "support/embedding_gemma2_native.rs"]
mod embedding_gemma2;
#[path = "support/encodec_native.rs"]
mod encodec;
#[path = "support/exaone45_merger_native.rs"]
mod exaone45_merger;
#[path = "support/fnet_native.rs"]
mod fnet;
#[path = "support/glm5_next_vision_native.rs"]
mod glm5_next_vision;
#[path = "support/glm_image_vq_native.rs"]
mod glm_image_vq;
#[path = "support/hifi_gan_native.rs"]
mod hifi_gan;
#[path = "support/higgs_audio_native.rs"]
mod higgs_audio;
#[path = "support/idefics3_connector_native.rs"]
mod idefics3_connector_native;
#[path = "support/internvl_vision_native.rs"]
mod internvl_vision;
#[path = "support/jev_head_native.rs"]
mod jev_head;
#[path = "support/layoutlm_native.rs"]
mod layoutlm;
#[path = "support/levit_native.rs"]
mod levit;
#[path = "support/lfm3_decoder_native.rs"]
mod lfm3_decoder;
#[path = "support/lfm3_vision_native.rs"]
mod lfm3_vision;
#[path = "support/lightglue_assignment_native.rs"]
mod lightglue_assignment;
#[path = "support/longformer_native.rs"]
mod longformer;
#[path = "support/masked_lm_native.rs"]
mod masked_lm;
#[path = "support/mgp_str_native.rs"]
mod mgp_str_native;
#[path = "support/minimax_m3_projector_native.rs"]
mod minimax_m3_projector;
#[path = "support/mistral_large4_projector_native.rs"]
mod mistral_large4_projector;
#[path = "support/mobilenet_native.rs"]
mod mobilenet;
#[path = "support/mobilevit_native.rs"]
mod mobilevit;
#[path = "support/modernbert_native.rs"]
mod modernbert;
#[path = "support/mpnet_native.rs"]
mod mpnet;
#[path = "support/muse_spark_audio_native.rs"]
mod muse_spark_audio;
#[path = "support/muse_vision_native.rs"]
mod muse_vision;
#[path = "support/muse_vision_projector_native.rs"]
mod muse_vision_projector;
#[path = "support/nemotron_rotary_audio_native.rs"]
mod nemotron_rotary_audio;
#[path = "support/poolformer_native.rs"]
mod poolformer;
#[path = "support/postnorm_rotary_native.rs"]
mod postnorm_rotary;
#[path = "support/bert_pretraining_native.rs"]
mod pretraining;
#[path = "support/qa_native.rs"]
mod qa;
#[path = "support/qianfan_projector_native.rs"]
mod qianfan_projector;
#[path = "support/qwen2_vl_tower_native.rs"]
mod qwen2_vl_tower;
#[path = "support/qwen4_vision_native.rs"]
mod qwen4_vision;
#[path = "support/regnet_native.rs"]
mod regnet;
#[path = "support/rembert_native.rs"]
mod rembert;
#[path = "support/resnet_native.rs"]
mod resnet;
#[path = "support/roformer_native.rs"]
mod roformer;
#[path = "support/rwkv4_step_native.rs"]
mod rwkv4_step;
#[path = "support/segformer_native.rs"]
mod segformer;
#[path = "support/segformer_segmentation.rs"]
mod segformer_segmentation;
#[path = "support/sequence_classification_native.rs"]
mod sequence_classification;
#[path = "support/siglip2_vision_native.rs"]
mod siglip2_vision;
#[path = "support/siglip_classifier_native.rs"]
mod siglip_classifier;
#[path = "support/siglip_joint_native.rs"]
mod siglip_joint;
#[path = "support/siglip_text_native.rs"]
mod siglip_text;
#[path = "support/squeezebert_native.rs"]
mod squeezebert;
#[path = "support/step3p7_projector_native.rs"]
mod step3p7_projector;
#[path = "support/swiftformer_native.rs"]
mod swiftformer;
#[path = "support/swin_native.rs"]
mod swin;
#[path = "support/t5_native.rs"]
mod t5;
#[path = "support/vit_native.rs"]
mod vit;
#[path = "support/waveform_native.rs"]
mod waveform;
#[path = "support/whisper_native.rs"]
mod whisper;
#[path = "support/xlm_native.rs"]
mod xlm;

const HIDDEN: usize = 4;
const INTERMEDIATE: usize = 6;
const HEADS: usize = 2;
const LAYERS: usize = 2;
const VOCAB: usize = 5;
const POSITIONS: usize = 8;
const EPSILON: f32 = 1e-5;

#[derive(Debug)]
struct Admission;

#[derive(Debug)]
struct Lease;

impl ExternalMappingAdmission for Admission {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(Lease))
    }
}

struct SourceTensor {
    shape: Vec<usize>,
    values: Vec<f32>,
}

type Weights = BTreeMap<String, SourceTensor>;

fn weights() -> Weights {
    let mut weights = BTreeMap::new();
    let mut state = 0x8cad_c397u32;
    let mut add = |name: String, shape: &[usize], scale: bool| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let value = (state >> 16) as f32 * (1.5 / 65535.) - 0.75;
                if scale { value + 1. } else { value }
            })
            .collect();
        assert!(
            weights
                .insert(
                    name,
                    SourceTensor {
                        shape: shape.to_vec(),
                        values
                    }
                )
                .is_none()
        );
    };
    add(
        "embeddings.word_embeddings.weight".into(),
        &[VOCAB, HIDDEN],
        false,
    );
    add(
        "embeddings.token_type_embeddings.weight".into(),
        &[2, HIDDEN],
        false,
    );
    add(
        "embeddings.position_embeddings.weight".into(),
        &[POSITIONS, HIDDEN],
        false,
    );
    add("embeddings.LayerNorm.weight".into(), &[HIDDEN], true);
    add("embeddings.LayerNorm.bias".into(), &[HIDDEN], false);
    for layer in 0..LAYERS {
        for (role, out, input) in [
            ("attention.self.query", HIDDEN, HIDDEN),
            ("attention.self.key", HIDDEN, HIDDEN),
            ("attention.self.value", HIDDEN, HIDDEN),
            ("attention.output.dense", HIDDEN, HIDDEN),
            ("intermediate.dense", INTERMEDIATE, HIDDEN),
            ("output.dense", HIDDEN, INTERMEDIATE),
        ] {
            add(
                format!("encoder.layer.{layer}.{role}.weight"),
                &[out, input],
                false,
            );
            add(format!("encoder.layer.{layer}.{role}.bias"), &[out], false);
        }
        for role in ["attention.output.LayerNorm", "output.LayerNorm"] {
            add(
                format!("encoder.layer.{layer}.{role}.weight"),
                &[HIDDEN],
                true,
            );
            add(
                format!("encoder.layer.{layer}.{role}.bias"),
                &[HIDDEN],
                false,
            );
        }
    }
    weights
}

fn write_checkpoint(root: &Path, weights: &Weights, masked_lm: bool, config: &Value) {
    let extra: &[(&str, &[usize], &[f32])] = if masked_lm {
        &[("cls.predictions.bias", &[VOCAB], &[0.; VOCAB])]
    } else {
        &[
            ("pooler.dense.bias", &[HIDDEN], &[0.; HIDDEN]),
            (
                "pooler.dense.weight",
                &[HIDDEN, HIDDEN],
                &[0.; HIDDEN * HIDDEN],
            ),
        ]
    };
    write_mapped_checkpoint(
        root,
        weights,
        config,
        |key| {
            Some(if masked_lm {
                format!("bert.{key}")
            } else {
                key.to_owned()
            })
        },
        extra,
    );
}

fn write_mapped_checkpoint(
    root: &Path,
    weights: &Weights,
    config: &Value,
    source_name: impl Fn(&str) -> Option<String>,
    extra: &[(&str, &[usize], &[f32])],
) {
    write_mapped_checkpoint_with_positions(root, weights, config, source_name, extra, None);
}

fn write_mapped_checkpoint_with_positions(
    root: &Path,
    weights: &Weights,
    config: &Value,
    source_name: impl Fn(&str) -> Option<String>,
    extra: &[(&str, &[usize], &[f32])],
    positions: Option<(&str, &[i64])>,
) {
    write_checkpoint_storage(
        root,
        weights,
        config,
        source_name,
        extra,
        positions,
        nxrt_ir::DataType::Float32,
    );
}

fn write_checkpoint_storage(
    root: &Path,
    weights: &Weights,
    config: &Value,
    source_name: impl Fn(&str) -> Option<String>,
    extra: &[(&str, &[usize], &[f32])],
    positions: Option<(&str, &[i64])>,
    storage: nxrt_ir::DataType,
) {
    fs::write(
        root.join("config.json"),
        serde_json::to_vec(config).unwrap(),
    )
    .unwrap();
    let mut header = serde_json::Map::new();
    let mut body = Vec::new();
    let mut append = |key: String, shape: &[usize], values: &[f32]| {
        let start = body.len();
        let dtype = if storage == nxrt_ir::DataType::Float16 {
            body.extend(
                values
                    .iter()
                    .flat_map(|&x| half::f16::from_f32(x).to_le_bytes()),
            );
            "F16"
        } else if storage == nxrt_ir::DataType::BFloat16 {
            body.extend(
                values
                    .iter()
                    .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()),
            );
            "BF16"
        } else {
            body.extend(values.iter().flat_map(|x| x.to_le_bytes()));
            "F32"
        };
        header.insert(
            key,
            json!({"dtype":dtype,"shape":shape,"data_offsets":[start,body.len()]}),
        );
    };
    for (key, tensor) in weights {
        if let Some(key) = source_name(key) {
            append(key, &tensor.shape, &tensor.values);
        }
    }
    for (name, shape, values) in extra {
        append((*name).into(), shape, values);
    }
    if let Some((name, values)) = positions {
        let start = body.len();
        body.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        header.insert(
            name.into(),
            json!({"dtype":"I64","shape":[1,values.len()],"data_offsets":[start,body.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(body);
    fs::write(root.join("model.safetensors"), bytes).unwrap();
}

fn config(masked_lm: bool) -> Value {
    json!({
        "model_type":"bert", "architectures":[if masked_lm {"BertForMaskedLM"} else {"BertModel"}],
        "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE,
        "num_hidden_layers":LAYERS, "num_attention_heads":HEADS, "vocab_size":VOCAB,
        "max_position_embeddings":POSITIONS, "type_vocab_size":2,
        "hidden_act":"gelu_pytorch_tanh", "layer_norm_eps":EPSILON, "torch_dtype":"float32"
    })
}

fn add(left: &[f32], right: &[f32]) -> Vec<f32> {
    left.iter().zip(right).map(|(a, b)| a + b).collect()
}

fn norm(weights: &Weights, name: &str, x: &[f32], epsilon: f32) -> Vec<f32> {
    let mean = x.iter().sum::<f32>() / x.len() as f32;
    let variance = x.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / x.len() as f32;
    let scale = &weights[&format!("{name}.weight")].values;
    let bias = &weights[&format!("{name}.bias")].values;
    x.iter()
        .enumerate()
        .map(|(i, x)| scale[i] * ((x - mean) / (variance + epsilon).sqrt()) + bias[i])
        .collect()
}

fn linear(weights: &Weights, name: &str, x: &[f32]) -> Vec<f32> {
    let rows = &weights[&format!("{name}.weight")].values;
    let bias = &weights[&format!("{name}.bias")].values;
    rows.chunks_exact(x.len())
        .zip(bias)
        .map(|(row, bias)| row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + bias)
        .collect()
}

fn reference(weights: &Weights, ids: &[i64], types: &[i64], keep: &[i64]) -> Vec<f32> {
    reference_encoder(weights, ids, Some(types), None, keep, EPSILON, tanh_gelu)
}

fn tanh_gelu(s: f32) -> f32 {
    0.5 * s * (1. + ((2. / std::f32::consts::PI).sqrt() * (s + 0.044715 * s.powi(3))).tanh())
}

fn reference_encoder(
    weights: &Weights,
    ids: &[i64],
    types: Option<&[i64]>,
    positions: Option<&[usize]>,
    keep: &[i64],
    epsilon: f32,
    activation: impl Fn(f32) -> f32,
) -> Vec<f32> {
    reference_encoder_with_layout(
        weights,
        ids,
        types,
        positions,
        keep,
        epsilon,
        (activation, false, true),
    )
}

fn reference_encoder_with_layout(
    weights: &Weights,
    ids: &[i64],
    types: Option<&[i64]>,
    positions: Option<&[usize]>,
    keep: &[i64],
    epsilon: f32,
    (activation, pre_norm, embedding_norm): (impl Fn(f32) -> f32, bool, bool),
) -> Vec<f32> {
    let row = |table: &str, row: usize| &weights[table].values[row * HIDDEN..(row + 1) * HIDDEN];
    let state: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, &token)| {
            let word = row("embeddings.word_embeddings.weight", token as usize);
            let position = row(
                "embeddings.position_embeddings.weight",
                positions.map_or(i, |positions| positions[i]),
            );
            let embedding = if let Some(types) = types {
                let segment = row("embeddings.token_type_embeddings.weight", types[i] as usize);
                add(&add(word, segment), position)
            } else {
                add(word, position)
            };
            if embedding_norm {
                norm(weights, "embeddings.LayerNorm", &embedding, epsilon)
            } else {
                embedding
            }
        })
        .collect();
    reference_blocks_with_layout(
        weights,
        state,
        keep,
        epsilon,
        0..LAYERS,
        (activation, |_, _, _| 0.),
        pre_norm,
    )
    .into_iter()
    .flat_map(|x| {
        if pre_norm {
            norm(weights, "encoder.LayerNorm", &x, epsilon)
        } else {
            x
        }
    })
    .collect()
}

fn reference_blocks(
    weights: &Weights,
    state: Vec<Vec<f32>>,
    keep: &[i64],
    epsilon: f32,
    activation: impl Fn(f32) -> f32,
    layer_order: impl IntoIterator<Item = usize>,
) -> Vec<Vec<f32>> {
    reference_blocks_with_bias(
        weights,
        state,
        keep,
        epsilon,
        activation,
        layer_order,
        |_, _, _| 0.,
    )
}

fn reference_blocks_with_bias(
    weights: &Weights,
    state: Vec<Vec<f32>>,
    keep: &[i64],
    epsilon: f32,
    activation: impl Fn(f32) -> f32,
    layer_order: impl IntoIterator<Item = usize>,
    bias: impl Fn(usize, usize, usize) -> f32,
) -> Vec<Vec<f32>> {
    reference_blocks_with_layout(
        weights,
        state,
        keep,
        epsilon,
        layer_order,
        (activation, bias),
        false,
    )
}

fn reference_blocks_with_layout(
    weights: &Weights,
    state: Vec<Vec<f32>>,
    keep: &[i64],
    epsilon: f32,
    layer_order: impl IntoIterator<Item = usize>,
    (activation, bias): (impl Fn(f32) -> f32, impl Fn(usize, usize, usize) -> f32),
    pre_norm: bool,
) -> Vec<Vec<f32>> {
    reference_blocks_with_qkv(
        weights,
        state,
        keep,
        epsilon,
        layer_order,
        (activation, bias, |_, _, _| {}),
        (pre_norm, HEADS),
    )
}

fn reference_blocks_with_qkv(
    weights: &Weights,
    mut state: Vec<Vec<f32>>,
    keep: &[i64],
    epsilon: f32,
    layer_order: impl IntoIterator<Item = usize>,
    (activation, bias, mut position): (
        impl Fn(f32) -> f32,
        impl Fn(usize, usize, usize) -> f32,
        impl FnMut(&str, usize, &mut [f32]),
    ),
    (pre_norm, heads): (bool, usize),
) -> Vec<Vec<f32>> {
    for layer in layer_order {
        let role = |name| format!("encoder.layer.{layer}.{name}");
        let normalized;
        let attention_input = if pre_norm {
            normalized = state
                .iter()
                .map(|x| norm(weights, &role("attention.output.LayerNorm"), x, epsilon))
                .collect::<Vec<_>>();
            &normalized
        } else {
            &state
        };
        let mut projection = |name| {
            attention_input
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let mut y = linear(weights, &role(name), x);
                    position(name, i, &mut y);
                    y
                })
                .collect::<Vec<_>>()
        };
        let q = projection("attention.self.query");
        let k = projection("attention.self.key");
        let v = projection("attention.self.value");
        let attention: Vec<_> = q
            .iter()
            .enumerate()
            .map(|(token, query)| {
                let mut attended = [0.; HIDDEN];
                let width = HIDDEN / heads;
                for head in 0..heads {
                    let start = head * width;
                    let end = start + width;
                    let valid = k.iter().enumerate().filter(|(index, _)| keep[*index] != 0);
                    let scores: Vec<_> = valid
                        .map(|(index, key)| {
                            let dot = query[start..end]
                                .iter()
                                .zip(&key[start..end])
                                .map(|(q, k)| q * k)
                                .sum::<f32>();
                            (
                                index,
                                dot / (width as f32).sqrt() + bias(head, token, index),
                            )
                        })
                        .collect();
                    let max = scores
                        .iter()
                        .map(|(_, score)| *score)
                        .fold(f32::NEG_INFINITY, f32::max);
                    let denominator = scores
                        .iter()
                        .map(|(_, score)| (score - max).exp())
                        .sum::<f32>();
                    for (index, score) in scores {
                        let probability = (score - max).exp() / denominator;
                        for feature in start..end {
                            attended[feature] += probability * v[index][feature];
                        }
                    }
                }
                let mut branch = linear(weights, &role("attention.output.dense"), &attended);
                if let Some(scale) = weights.get(&role("ls1")) {
                    for (value, factor) in branch.iter_mut().zip(&scale.values) {
                        *value *= factor;
                    }
                }
                let residual = add(&state[token], &branch);
                if pre_norm {
                    residual
                } else {
                    norm(
                        weights,
                        &role("attention.output.LayerNorm"),
                        &residual,
                        epsilon,
                    )
                }
            })
            .collect();
        state = attention
            .iter()
            .map(|x| {
                let normalized;
                let input = if pre_norm {
                    normalized = norm(weights, &role("output.LayerNorm"), x, epsilon);
                    &normalized
                } else {
                    x
                };
                let mut hidden = linear(weights, &role("intermediate.dense"), input);
                for value in &mut hidden {
                    *value = activation(*value);
                }
                let mut branch = linear(weights, &role("output.dense"), &hidden);
                if let Some(scale) = weights.get(&role("ls2")) {
                    for (value, factor) in branch.iter_mut().zip(&scale.values) {
                        *value *= factor;
                    }
                }
                let residual = add(x, &branch);
                if pre_norm {
                    residual
                } else {
                    norm(weights, &role("output.LayerNorm"), &residual, epsilon)
                }
            })
            .collect();
    }
    state
}

fn distilbert_weight_key(key: &str) -> Option<String> {
    if key.starts_with("embeddings.token_type_embeddings.") {
        return None;
    }
    let name = key
        .replace("encoder.layer.", "transformer.layer.")
        .replace(".attention.self.query.", ".attention.q_lin.")
        .replace(".attention.self.key.", ".attention.k_lin.")
        .replace(".attention.self.value.", ".attention.v_lin.")
        .replace(".attention.output.dense.", ".attention.out_lin.")
        .replace(".intermediate.dense.", ".ffn.lin1.");
    if let Some(stem) = name.strip_suffix(".attention.output.LayerNorm.weight") {
        return Some(format!("{stem}.sa_layer_norm.weight"));
    }
    if let Some(stem) = name.strip_suffix(".attention.output.LayerNorm.bias") {
        return Some(format!("{stem}.sa_layer_norm.bias"));
    }
    Some(
        name.replace(".output.LayerNorm.", ".output_layer_norm.")
            .replace(".output.dense.", ".ffn.lin2."),
    )
}

fn gelu_exact(value: f32) -> f32 {
    let z = f64::from(value) * std::f64::consts::FRAC_1_SQRT_2;
    let step = z / 64.;
    let interior: f64 = (1..64)
        .map(|i| {
            let x = f64::from(i) * step;
            (if i % 2 == 0 { 2. } else { 4. }) * (-x * x).exp()
        })
        .sum();
    let erf = (2. / std::f64::consts::PI.sqrt()) * step * (1. + interior + (-z * z).exp()) / 3.;
    (0.5 * f64::from(value) * (1. + erf)) as f32
}

#[test]
fn distilbert_extracts_masked_hidden_states_without_segment_inputs() {
    let root = tempfile::tempdir().unwrap();
    let weights = weights();
    let config = json!({
        "model_type":"distilbert","architectures":["DistilBertForMaskedLM"],
        "dim":HIDDEN, "hidden_dim":INTERMEDIATE, "n_layers":LAYERS, "n_heads":HEADS,
        "vocab_size":VOCAB, "max_position_embeddings":POSITIONS, "activation":"gelu",
        "sinusoidal_pos_embds":true, "torch_dtype":"float32"
    });
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config,
        |key| distilbert_weight_key(key).map(|name| format!("distilbert.{name}")),
        &[("vocab_projector.bias", &[VOCAB], &[0.; VOCAB])],
    );
    let imported =
        import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|error| panic!("{error:#}"));
    let graph = imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(
        graph
            .nodes()
            .iter()
            .all(|(_, node)| node.is_default_domain())
    );
    assert!(
        imported
            .weights
            .named_initializer("vocab_projector.bias")
            .is_none()
    );
    for (key, tensor) in &weights {
        let Some(name) = distilbert_weight_key(key) else {
            continue;
        };
        let key = format!("distilbert.{name}");
        let bound = imported
            .weights
            .named_initializer(&key)
            .expect("retained original DistilBERT tensor");
        let bytes = tensor
            .values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(
            imported.weights.bytes(bound.weight()).unwrap(),
            bytes,
            "{key}"
        );
        assert!(
            imported
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some(),
            "{key}"
        );
    }
    let ids = [2, 1, 4];
    let mask = [1, 1, 0];
    let expected = reference_encoder(&weights, &ids, None, None, &mask, 1e-12, gelu_exact);
    let unmasked = reference_encoder(&weights, &ids, None, None, &[1; 3], 1e-12, gelu_exact);
    assert!(
        expected
            .iter()
            .zip(unmasked)
            .any(|(a, b)| (a - b).abs() > 0.001)
    );
    let ids = Tensor::from_i64(&[1, 3], &ids).unwrap();
    let mask = Tensor::from_i64(&[1, 3], &mask).unwrap();
    for optimization in ["none", "all"] {
        let mut session = crate::checked_model(graph.clone(), imported.weights.clone())
            .execution_provider(crate::cpu_for_test(optimization))
            .build()
            .unwrap();
        assert_eq!(
            session
                .inputs()
                .iter()
                .map(|port| port.name.as_str())
                .collect::<Vec<_>>(),
            ["input_ids", "attention_mask"],
        );
        let outputs = session
            .run(&[("input_ids", &ids), ("attention_mask", &mask)])
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].dtype, DataType::Float32);
        assert_eq!(outputs[0].shape, [1, 3, HIDDEN]);
        for (index, (got, want)) in outputs[0]
            .to_vec_f32()
            .into_iter()
            .zip(&expected)
            .enumerate()
        {
            assert!(
                got.is_finite() && (got - want).abs() < 0.00015,
                "{optimization} hidden[{index}]: {got} vs {want}"
            );
        }
    }
}

#[test]
fn roberta_profiles_count_non_padding_tokens_independently_of_the_attention_mask() {
    let weights = weights();
    let ids = [2, 1, 3, 4, 1];
    let types = [0, 0, 1, 0, 0];
    let mask = [1, 0, 0, 1, 0];
    let positions = [2, 1, 3, 4, 1];
    let expected = reference_encoder(
        &weights,
        &ids,
        Some(&types),
        Some(&positions),
        &mask,
        EPSILON,
        tanh_gelu,
    );
    for (control, wrong_positions) in [
        ("sequence-order positions", [0, 1, 2, 3, 4]),
        ("positions derived from the attention mask", [2, 1, 1, 3, 1]),
    ] {
        let wrong = reference_encoder(
            &weights,
            &ids,
            Some(&types),
            Some(&wrong_positions),
            &mask,
            EPSILON,
            tanh_gelu,
        );
        assert!(
            expected
                .iter()
                .zip(wrong)
                .any(|(a, b)| (a - b).abs() > 0.001),
            "fixture must detect {control}"
        );
    }

    for (model_type, class, masked_lm) in [
        ("roberta", "RobertaModel", false),
        ("xlm-roberta", "XLMRobertaForMaskedLM", true),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut config = config(false);
        config["model_type"] = json!(model_type);
        config["architectures"] = json!([class]);
        config["pad_token_id"] = json!(1);
        let heads: &[(&str, &[usize], &[f32])] = if masked_lm {
            &[("lm_head.bias", &[VOCAB], &[0.; VOCAB])]
        } else {
            &[("pooler.dense.bias", &[HIDDEN], &[0.; HIDDEN])]
        };
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &config,
            |key| {
                Some(if masked_lm {
                    format!("roberta.{key}")
                } else {
                    key.to_owned()
                })
            },
            heads,
        );
        let imported =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        assert_eq!(imported.model.max_sequence_length, POSITIONS - 2);
        assert!(imported.weights.named_initializer("lm_head.bias").is_none());
        assert!(
            imported
                .weights
                .named_initializer("pooler.dense.bias")
                .is_none()
        );
        let position_key = if masked_lm {
            "roberta.embeddings.position_embeddings.weight"
        } else {
            "embeddings.position_embeddings.weight"
        };
        let bound = imported.weights.named_initializer(position_key).unwrap();
        let bytes = weights["embeddings.position_embeddings.weight"]
            .values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(imported.weights.bytes(bound.weight()).unwrap(), bytes);
        assert!(
            imported
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, node)| node.op_type == "CumSum")
                .count(),
            1
        );
        // Padding-relative positions use the counts directly. A separate
        // absolute position range would be unused by this encoder.
        assert!(
            !graph
                .nodes()
                .iter()
                .any(|(_, node)| node.op_type == "Range")
        );
        let ids = Tensor::from_i64(&[1, 5], &ids).unwrap();
        let mask = Tensor::from_i64(&[1, 5], &mask).unwrap();
        let types = Tensor::from_i64(&[1, 5], &types).unwrap();
        for optimization in ["none", "all"] {
            let mut session = crate::checked_model(graph.clone(), imported.weights.clone())
                .execution_provider(crate::cpu_for_test(optimization))
                .build()
                .unwrap();
            let outputs = session
                .run(&[
                    ("input_ids", &ids),
                    ("attention_mask", &mask),
                    ("token_type_ids", &types),
                ])
                .unwrap();
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].dtype, DataType::Float32);
            assert_eq!(outputs[0].shape, [1, 5, HIDDEN]);
            for (index, (got, want)) in outputs[0]
                .to_vec_f32()
                .into_iter()
                .zip(&expected)
                .enumerate()
            {
                assert!(
                    got.is_finite() && (got - want).abs() < 0.00015,
                    "{model_type} {optimization} hidden[{index}]: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn bert_extracts_hidden_states_with_padding_and_segment_types() {
    let weights = weights();
    let ids = [2, 1, 4];
    let segments = [0, 1, 1];
    let mask = [1, 1, 0];
    let expected = reference(&weights, &ids, &segments, &mask);
    for (control, alternative) in [
        (
            "all segment IDs zero",
            reference(&weights, &ids, &[0; 3], &mask),
        ),
        (
            "no masked keys",
            reference(&weights, &ids, &segments, &[1; 3]),
        ),
    ] {
        assert!(
            expected
                .iter()
                .zip(alternative)
                .any(|(a, b)| (a - b).abs() > 0.001),
            "fixture must detect {control}"
        );
    }
    for masked_lm in [false, true] {
        let root = tempfile::tempdir().unwrap();
        write_checkpoint(root.path(), &weights, masked_lm, &config(masked_lm));
        let imported =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        assert_eq!(imported.model.output_name, "hidden_states");
        assert!(
            imported
                .weights
                .named_initializer("cls.predictions.bias")
                .is_none()
        );
        assert!(
            imported
                .weights
                .named_initializer("pooler.dense.weight")
                .is_none()
        );
        for (key, source) in &weights {
            let key = if masked_lm {
                format!("bert.{key}")
            } else {
                key.clone()
            };
            let bound = imported
                .weights
                .named_initializer(&key)
                .expect("retained source initializer");
            let expected_bytes = source
                .values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>();
            assert_eq!(
                imported.weights.bytes(bound.weight()).unwrap(),
                expected_bytes,
                "{key}"
            );
            assert!(
                imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .is_some(),
                "{key}"
            );
        }
        let ids = Tensor::from_i64(&[1, 3], &ids).unwrap();
        let segments = Tensor::from_i64(&[1, 3], &segments).unwrap();
        let mask = Tensor::from_i64(&[1, 3], &mask).unwrap();
        for optimization in ["none", "all"] {
            let mut session = crate::checked_model(graph.clone(), imported.weights.clone())
                .execution_provider(crate::cpu_for_test(optimization))
                .build()
                .unwrap();
            let output = session
                .run(&[
                    ("input_ids", &ids),
                    ("attention_mask", &mask),
                    ("token_type_ids", &segments),
                ])
                .unwrap();
            assert_eq!(output.len(), 1);
            assert_eq!(output[0].dtype, DataType::Float32);
            assert_eq!(output[0].shape, [1, 3, HIDDEN]);
            for (index, (got, want)) in output[0]
                .to_vec_f32()
                .into_iter()
                .zip(&expected)
                .enumerate()
            {
                assert!(
                    got.is_finite() && (got - want).abs() < 0.00015,
                    "{optimization} hidden[{index}]: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn bert_rejects_the_wrong_task_and_unsupported_source_contracts() {
    let root = tempfile::tempdir().unwrap();
    let weights = weights();
    write_checkpoint(root.path(), &weights, false, &config(false));
    let error = import_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        .err()
        .expect("BERT is not a causal decoder");
    assert!(format!("{error:#}").contains("use import_encoder_checkpoint"));
    for (field, value) in [
        ("is_decoder", json!(true)),
        ("position_embedding_type", json!("relative_key")),
        ("architectures", json!(["BertForMultipleChoice"])),
        ("auto_map", json!({"AutoModel": "other.Model"})),
    ] {
        let mut config = config(false);
        config[field] = value;
        write_checkpoint(root.path(), &weights, false, &config);
        let error =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .err()
                .expect("source semantics must not be changed");
        let message = format!("{error:#}");
        let expected = if field == "is_decoder" {
            "requires bidirectional"
        } else {
            field
        };
        assert!(message.contains(expected), "{message}");
    }
}
