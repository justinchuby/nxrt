use super::{Admission, SourceTensor, Weights, gelu_exact, linear, norm, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, WaveformMask, import_data2vec_audio_checkpoint, import_hubert_checkpoint,
    import_sew_checkpoint, import_sew_d_checkpoint, import_unispeech_checkpoint,
    import_unispeech_sat_checkpoint, import_wav2vec2_checkpoint,
    import_waveform_classification_checkpoint, import_waveform_ctc_checkpoint,
    import_waveform_xvector_checkpoint, import_wavlm_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const HIDDEN: usize = 4;
const INTERMEDIATE: usize = 7;
const HEADS: usize = 2;
const GROUPS: usize = 2;
const STEM: [(usize, usize, usize); 2] = [(3, 3, 2), (3, 2, 2)];
const FEATURES: usize = 3;
const LABELS: usize = 6;
// Deliberately differs from the stem normalization epsilon.
const EPS: f32 = 0.003;
const POSITION: &str = "encoder.pos_conv_embed.conv";
const STACK: &str = "encoder.pos_conv_embed.layers";
const LAYER: &str = "encoder.layers.0";
const RELATIVE_TABLE: &str = "encoder.layers.0.attention.rel_attn_embed.weight";
const BUCKETS: usize = 12;
const DISTANCE: usize = 7;

fn config(layer_norm: bool, kernel: usize, bias: bool) -> Value {
    json!({
        "model_type": "wav2vec2", "architectures": ["Wav2Vec2Model"], "dtype": "float32",
        "hidden_size": HIDDEN, "num_hidden_layers": 1, "num_attention_heads": HEADS,
        "intermediate_size": INTERMEDIATE, "layer_norm_eps": EPS,
        "conv_dim": STEM.map(|(c, _, _)| c), "conv_kernel": STEM.map(|(_, k, _)| k),
        "conv_stride": STEM.map(|(_, _, s)| s), "conv_bias": bias,
        "feat_extract_norm": if layer_norm { "layer" } else { "group" },
        "num_conv_pos_embeddings": kernel, "num_conv_pos_embedding_groups": GROUPS,
        "apply_spec_augment": true, "mask_time_prob": 0.05, "layerdrop": 0.2
    })
}

fn position_names(legacy: bool) -> (String, String) {
    let (g, v) = if legacy {
        ("weight_g", "weight_v")
    } else {
        (
            "parametrizations.weight.original0",
            "parametrizations.weight.original1",
        )
    };
    (format!("{POSITION}.{g}"), format!("{POSITION}.{v}"))
}

fn fixture(layer_norm: bool, kernel: usize, bias: bool, legacy: bool) -> Weights {
    let mut weights = Weights::new();
    let mut state = 0x7d16_4b83u32;
    let mut put = |name, shape: &[usize], center| {
        let values = (0..shape.iter().product::<usize>())
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                center + (state >> 24) as f32 * (0.82 / 255.) - 0.41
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
    let mut channels = 1;
    for (i, (out, kernel, _)) in STEM.into_iter().enumerate() {
        let root = format!("feature_extractor.conv_layers.{i}");
        put(format!("{root}.conv.weight"), &[out, channels, kernel], 0.);
        if bias {
            put(format!("{root}.conv.bias"), &[out], 0.);
        }
        if layer_norm || i == 0 {
            put(format!("{root}.layer_norm.weight"), &[out], 1.);
            put(format!("{root}.layer_norm.bias"), &[out], 0.);
        }
        channels = out;
    }
    let (magnitude, direction) = position_names(legacy);
    put(magnitude, &[1, 1, kernel], 0.9);
    put(direction, &[HIDDEN, HIDDEN / GROUPS, kernel], 0.);
    put(format!("{POSITION}.bias"), &[HIDDEN], 0.);
    for (name, width) in [
        ("feature_projection.layer_norm".into(), FEATURES),
        ("encoder.layer_norm".into(), HIDDEN),
        (format!("{LAYER}.layer_norm"), HIDDEN),
        (format!("{LAYER}.final_layer_norm"), HIDDEN),
    ] {
        put(format!("{name}.weight"), &[width], 1.);
        put(format!("{name}.bias"), &[width], 0.);
    }
    for (name, out, inp) in [
        ("feature_projection.projection".into(), HIDDEN, FEATURES),
        (format!("{LAYER}.attention.q_proj"), HIDDEN, HIDDEN),
        (format!("{LAYER}.attention.k_proj"), HIDDEN, HIDDEN),
        (format!("{LAYER}.attention.v_proj"), HIDDEN, HIDDEN),
        (format!("{LAYER}.attention.out_proj"), HIDDEN, HIDDEN),
        (
            format!("{LAYER}.feed_forward.intermediate_dense"),
            INTERMEDIATE,
            HIDDEN,
        ),
        (
            format!("{LAYER}.feed_forward.output_dense"),
            HIDDEN,
            INTERMEDIATE,
        ),
    ] {
        put(format!("{name}.weight"), &[out, inp], 0.);
        put(format!("{name}.bias"), &[out], 0.);
    }
    put("masked_spec_embed".into(), &[HIDDEN], 0.);
    weights
}

fn stacked_fixture(cfg: &mut Value, kernel: usize, bias: bool) -> Weights {
    let mut w = fixture(true, kernel, bias, false);
    let (g, v) = position_names(false);
    w.remove(&g).unwrap();
    w.remove(&v).unwrap();
    w.remove(&format!("{POSITION}.bias")).unwrap();
    cfg["num_conv_pos_embeddings"] = json!(2);
    cfg["conv_pos_kernel_size"] = json!(kernel);
    for i in 0..2 {
        let weight_shape = vec![HIDDEN, HIDDEN / GROUPS, kernel];
        let values = (0..weight_shape.iter().product())
            .map(|n| ((n * 17 + 3 + i * 19) % 31) as f32 * 0.041 - 0.51)
            .collect();
        w.insert(
            format!("{STACK}.{i}.conv.weight"),
            SourceTensor {
                shape: weight_shape,
                values,
            },
        );
        w.insert(
            format!("{STACK}.{i}.conv.bias"),
            SourceTensor {
                shape: vec![HIDDEN],
                values: (0..HIDDEN).map(|d| (d + i) as f32 * 0.093 - 0.24).collect(),
            },
        );
    }
    w
}

fn relative_fixture(cfg: &mut Value, layers: usize) -> Weights {
    let mut w = fixture(true, 4, true, false);
    cfg["num_hidden_layers"] = json!(layers);
    cfg["num_buckets"] = json!(BUCKETS);
    cfg["max_bucket_distance"] = json!(DISTANCE);
    let next: Vec<_> = w
        .iter()
        .filter_map(|(name, tensor)| {
            let role = name.strip_prefix("encoder.layers.0.")?;
            Some((role.to_owned(), tensor.shape.clone(), tensor.values.clone()))
        })
        .collect();
    for i in 1..layers {
        for (role, shape, values) in &next {
            w.insert(
                format!("encoder.layers.{i}.{role}"),
                SourceTensor {
                    shape: shape.clone(),
                    values: values.iter().map(|x| x * 0.81 + i as f32 * 0.05).collect(),
                },
            );
        }
    }
    w.insert(
        RELATIVE_TABLE.into(),
        SourceTensor {
            shape: vec![BUCKETS, HEADS],
            values: (0..BUCKETS * HEADS)
                .map(|i| (((i * 13 + 19) % 31) as f32 - 15.) * 0.092)
                .collect(),
        },
    );
    for i in 0..layers {
        let stem = format!("encoder.layers.{i}.attention.gru_rel_pos");
        for (role, shape) in [
            ("_linear.weight", vec![8, HIDDEN / HEADS]),
            ("_linear.bias", vec![8]),
            ("_const", vec![1, HEADS, 1, 1]),
        ] {
            w.insert(
                format!("{stem}{role}"),
                SourceTensor {
                    values: (0..shape.iter().product())
                        .map(|n| (((n * 17 + 3 + i * 19) % 31) as f32 - 15.) * 0.081)
                        .collect(),
                    shape,
                },
            );
        }
    }
    w
}

fn conv(
    x: &[Vec<f32>],
    weight: &SourceTensor,
    bias: Option<&SourceTensor>,
    groups: usize,
    stride: usize,
    pad: usize,
) -> Vec<Vec<f32>> {
    let [out, inp, kernel] = weight.shape[..] else {
        panic!("rank-three fixture")
    };
    let frames = 1 + (x.len() + 2 * pad - kernel) / stride;
    (0..frames)
        .map(|i| {
            (0..out)
                .map(|d| {
                    let mut sum = bias.map_or(0., |b| b.values[d]);
                    let group = d / (out / groups);
                    for c in 0..inp {
                        for k in 0..kernel {
                            if let Some(frame) =
                                (i * stride + k).checked_sub(pad).and_then(|i| x.get(i))
                            {
                                sum += frame[group * inp + c]
                                    * weight.values[(d * inp + c) * kernel + k];
                            }
                        }
                    }
                    sum
                })
                .collect()
        })
        .collect()
}

fn stem(w: &Weights, samples: &[f32], layer_norm: bool) -> Vec<Vec<f32>> {
    let mut x: Vec<_> = samples.iter().map(|&s| vec![s]).collect();
    for (i, (channels, _, stride)) in STEM.into_iter().enumerate() {
        let name = format!("feature_extractor.conv_layers.{i}");
        x = conv(
            &x,
            &w[&format!("{name}.conv.weight")],
            w.get(&format!("{name}.conv.bias")),
            1,
            stride,
            0,
        );
        if layer_norm {
            for frame in &mut x {
                *frame = norm(w, &format!("{name}.layer_norm"), frame, 1e-5);
            }
        } else if i == 0 {
            for d in 0..channels {
                let mean = x.iter().map(|f| f[d]).sum::<f32>() / x.len() as f32;
                let variance =
                    x.iter().map(|f| (f[d] - mean).powi(2)).sum::<f32>() / x.len() as f32;
                let weight = w[&format!("{name}.layer_norm.weight")].values[d];
                let bias = w[&format!("{name}.layer_norm.bias")].values[d];
                for frame in &mut x {
                    frame[d] = weight * (frame[d] - mean) / (variance + 1e-5).sqrt() + bias;
                }
            }
        }
        for value in x.iter_mut().flatten() {
            *value = gelu_exact(*value);
        }
    }
    if w.contains_key("feature_projection.layer_norm.weight") {
        x.iter()
            .map(|f| norm(w, "feature_projection.layer_norm", f, EPS))
            .collect()
    } else {
        x
    }
}

fn encoder(
    w: &Weights,
    features: &[Vec<f32>],
    valid: usize,
    kernel: usize,
    legacy: bool,
    pre: bool,
) -> Vec<Vec<f32>> {
    let mut x: Vec<_> = features
        .iter()
        .map(|f| linear(w, "feature_projection.projection", f))
        .collect();
    for frame in &mut x[valid..] {
        frame.fill(0.);
    }
    let position = if w.contains_key(&format!("{STACK}.0.conv.weight")) {
        let mut y = x.clone();
        for i in 0..2 {
            y = conv(
                &y,
                &w[&format!("{STACK}.{i}.conv.weight")],
                Some(&w[&format!("{STACK}.{i}.conv.bias")]),
                GROUPS,
                1,
                kernel / 2,
            );
            if kernel.is_multiple_of(2) {
                y.pop();
            }
            for row in &mut y {
                let mean = row.iter().sum::<f32>() / HIDDEN as f32;
                let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / HIDDEN as f32;
                row.iter_mut()
                    .for_each(|x| *x = gelu_exact((*x - mean) / (variance + 1e-5).sqrt()));
            }
        }
        y
    } else {
        weight_normalized_position(w, &x, kernel, legacy)
    };
    for (frame, pos) in x.iter_mut().zip(position) {
        for (f, p) in frame.iter_mut().zip(pos) {
            *f += p;
        }
        if !pre {
            *frame = norm(w, "encoder.layer_norm", frame, EPS);
        }
    }
    scalar_attention_ffn(w, x, valid, pre)
}

fn weight_normalized_position(
    w: &Weights,
    x: &[Vec<f32>],
    kernel: usize,
    legacy: bool,
) -> Vec<Vec<f32>> {
    let (g, v) = position_names(legacy);
    let v = &w[&v];
    let g = &w[&g].values;
    let mut effective = SourceTensor {
        shape: v.shape.clone(),
        values: v.values.clone(),
    };
    for (k, &magnitude) in g.iter().enumerate() {
        let length = v
            .values
            .iter()
            .skip(k)
            .step_by(kernel)
            .map(|p| p * p)
            .sum::<f32>()
            .sqrt();
        for value in effective.values.iter_mut().skip(k).step_by(kernel) {
            *value *= magnitude / length;
        }
    }
    let mut position = conv(
        x,
        &effective,
        Some(&w[&format!("{POSITION}.bias")]),
        GROUPS,
        1,
        kernel / 2,
    );
    if kernel.is_multiple_of(2) {
        position.pop();
    }
    for value in position.iter_mut().flatten() {
        *value = gelu_exact(*value);
    }
    position
}

fn scalar_attention_ffn(
    w: &Weights,
    mut x: Vec<Vec<f32>>,
    valid: usize,
    pre: bool,
) -> Vec<Vec<f32>> {
    let stem = |i| format!("encoder.layers.{i}");
    let layers = (0..)
        .take_while(|&i| w.contains_key(&format!("{}.layer_norm.weight", stem(i))))
        .count();
    let mix = w.get("layer_weights").map(|weights| {
        let sum: f32 = weights.values.iter().map(|x| x.exp()).sum();
        weights
            .values
            .iter()
            .map(|x| x.exp() / sum)
            .collect::<Vec<_>>()
    });
    let mut mixed = mix.as_ref().map(|mix| {
        x.iter()
            .map(|row| row.iter().map(|v| mix[0] * v).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    });
    for i in 0..layers {
        x = scalar_block(w, x, valid, pre, &stem(i));
        if let (Some(mix), Some(y)) = (&mix, &mut mixed) {
            for (a, b) in y.iter_mut().flatten().zip(x.iter().flatten()) {
                *a += mix[i + 1] * b;
            }
        }
    }
    if let Some(y) = mixed {
        y
    } else if pre {
        x.iter()
            .map(|row| norm(w, "encoder.layer_norm", row, EPS))
            .collect()
    } else {
        x
    }
}

fn scalar_block(
    w: &Weights,
    x: Vec<Vec<f32>>,
    valid: usize,
    pre: bool,
    stem: &str,
) -> Vec<Vec<f32>> {
    let relative = w.get(RELATIVE_TABLE);
    let attn_input = if pre {
        x.iter()
            .map(|f| norm(w, &format!("{stem}.layer_norm"), f, EPS))
            .collect()
    } else {
        x.clone()
    };
    let project = |role: &str| -> Vec<Vec<f32>> {
        attn_input
            .iter()
            .map(|f| linear(w, &format!("{stem}.attention.{role}_proj"), f))
            .collect()
    };
    let (q, k, v) = (project("q"), project("k"), project("v"));
    let head_width = HIDDEN / HEADS;
    x.iter()
        .zip(q)
        .enumerate()
        .map(|(i, (frame, query))| {
            let mut attended = [0.; HIDDEN];
            for h in 0..HEADS {
                let d = h * head_width;
                let factor = relative.map(|_| {
                    let parts = linear(
                        w,
                        &format!("{stem}.attention.gru_rel_pos_linear"),
                        &attn_input[i][d..d + head_width],
                    );
                    let sigmoid = |x: f32| 1. / (1. + (-x).exp());
                    let a = sigmoid(parts[..4].iter().sum());
                    let b = sigmoid(parts[4..].iter().sum());
                    let scale = w[&format!("{stem}.attention.gru_rel_pos_const")].values[h];
                    2. + a * (b * scale - 1.)
                });
                let scores: Vec<_> = k[..valid]
                    .iter()
                    .enumerate()
                    .map(|(j, key)| {
                        if let (Some(relative), Some(factor)) = (relative, factor) {
                            let scale = (head_width as f64).sqrt().recip() as f32;
                            let dot: f32 = (d..d + head_width)
                                .map(|k| (query[k] * scale) * key[k])
                                .sum();
                            dot + factor * relative.values[relative_bucket(i, j) * HEADS + h]
                        } else {
                            (d..d + head_width).map(|j| query[j] * key[j]).sum::<f32>()
                                / (head_width as f32).sqrt()
                        }
                    })
                    .collect();
                let high = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp: Vec<_> = scores.iter().map(|s| (s - high).exp()).collect();
                let denominator = exp.iter().sum::<f32>();
                for j in d..d + head_width {
                    attended[j] = v[..valid]
                        .iter()
                        .zip(&exp)
                        .map(|(v, e)| v[j] * e)
                        .sum::<f32>()
                        / denominator;
                }
            }
            let attended = linear(w, &format!("{stem}.attention.out_proj"), &attended);
            let residual = super::add(frame, &attended);
            let input = if pre {
                norm(w, &format!("{stem}.final_layer_norm"), &residual, EPS)
            } else {
                norm(w, &format!("{stem}.layer_norm"), &residual, EPS)
            };
            let intermediate: Vec<_> = linear(
                w,
                &format!("{stem}.feed_forward.intermediate_dense"),
                &input,
            )
            .into_iter()
            .map(gelu_exact)
            .collect();
            let output = linear(
                w,
                &format!("{stem}.feed_forward.output_dense"),
                &intermediate,
            );
            if pre {
                super::add(&residual, &output)
            } else {
                norm(
                    w,
                    &format!("{stem}.final_layer_norm"),
                    &super::add(&input, &output),
                    EPS,
                )
            }
        })
        .collect()
}

fn relative_bucket(query: usize, key: usize) -> usize {
    let half = BUCKETS / 2;
    let exact = half / 2;
    let distance = query.abs_diff(key);
    let bucket = if distance < exact {
        distance
    } else {
        let scaled = (distance as f32 / exact as f32).ln()
            / (DISTANCE as f64 / exact as f64).ln() as f32
            * (half - exact) as f32;
        ((exact as f32 + scaled) as usize).min(half - 1)
    };
    usize::from(key > query) * half + bucket
}

fn write(root: &Path, weights: &Weights, cfg: &Value) {
    write_mapped_checkpoint(root, weights, cfg, |name| Some(name.into()), &[]);
}

fn unispeech_training_metadata(cfg: &mut Value, family: &str) {
    match family {
        "unispeech" => cfg["num_ctc_classes"] = json!(17),
        "unispeech-sat" => {
            cfg["num_clusters"] = json!(504);
            cfg["mask_time_prob"] = json!(0.);
        }
        _ => {}
    }
}

#[test]
fn waveform_features_and_mask_match_scalar_oracle() {
    for (family, class, layer_norm, kernel, bias, legacy) in [
        ("wav2vec2", "Wav2Vec2Model", false, 4, false, false),
        ("wav2vec2", "Wav2Vec2Model", true, 3, true, true),
        ("unispeech", "UniSpeechModel", false, 4, false, false),
        ("unispeech-sat", "UniSpeechSatModel", true, 3, true, true),
    ] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(layer_norm, kernel, bias, legacy);
        let mut cfg = config(layer_norm, kernel, bias);
        cfg["model_type"] = json!(family);
        cfg["architectures"] = json!([class]);
        unispeech_training_metadata(&mut cfg, family);
        write(root.path(), &w, &cfg);
        let import = match family {
            "unispeech" => import_unispeech_checkpoint,
            "unispeech-sat" => import_unispeech_sat_checkpoint,
            _ => import_wav2vec2_checkpoint,
        };
        let bytes = fs::read(root.path().join("model.safetensors")).unwrap();
        let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[8..data]).unwrap();
        for mode in [WaveformMask::RightPadded, WaveformMask::Unmasked] {
            let imported = import(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
                mode,
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
            assert_eq!(imported.geometry.receptive_field(), 5);
            assert_eq!(imported.geometry.frames(4), None);
            assert_eq!(imported.geometry.frames(8), Some(1));
            assert_eq!(imported.geometry.frames(9), Some(2));
            assert_eq!(imported.graph.opset_imports().len(), 1);
            assert_eq!(imported.graph.opset_import(""), Some(29));
            assert!(
                imported
                    .graph
                    .nodes()
                    .values()
                    .all(|n| n.is_default_domain())
            );
            let names: Vec<_> = imported
                .graph
                .outputs()
                .iter()
                .map(|&id| imported.graph.value(id).name.as_deref().unwrap())
                .collect();
            assert_eq!(names, ["last_hidden_state", "extract_features"]);
            for key in w.keys() {
                let bound = imported.weights.named_initializer(key);
                if key == "masked_spec_embed" {
                    assert!(bound.is_none());
                } else {
                    let bound = bound.unwrap_or_else(|| panic!("no mapping for {key}"));
                    let (_, offset, len) = imported
                        .weights
                        .external_mmap_provenance(bound.weight())
                        .unwrap();
                    let range = &header[key.as_str()]["data_offsets"];
                    let start = range[0].as_u64().unwrap() as usize;
                    let end = range[1].as_u64().unwrap() as usize;
                    assert_eq!((offset, len), (data + start, end - start));
                    assert_eq!(bound.weight().dtype(), DataType::Float32);
                }
            }
            let mut session = InferenceSession::builder()
                .model_graph(super::quality::checked(imported.graph), imported.weights)
                .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
                .build()
                .unwrap();
            for (samples, valid_samples) in [(13, [8, 13]), (17, [9, 15])] {
                let wave: Vec<_> = (0..2 * samples)
                    .map(|i| ((i * 13 + 7) % 29) as f32 * 0.12 - 1.8)
                    .collect();
                let mask: Vec<i64> = valid_samples
                    .into_iter()
                    .flat_map(|valid| (0..samples).map(move |i| i64::from(i < valid)))
                    .collect();
                let input = Tensor::from_f32(&[2, samples], &wave).unwrap();
                let mask = Tensor::from_i64(&[2, samples], &mask).unwrap();
                let mut feeds = vec![("input_values", &input)];
                if mode == WaveformMask::RightPadded {
                    feeds.push(("attention_mask", &mask));
                }
                let outputs = session.run(&feeds).unwrap();
                let [hidden, features] = outputs.as_slice() else {
                    panic!("expected two outputs")
                };
                let frames = imported.geometry.frames(samples).unwrap();
                assert_eq!(hidden.shape, [2, frames, HIDDEN]);
                assert_eq!(features.shape, [2, frames, FEATURES]);
                let mut expected_features = Vec::new();
                let mut expected_hidden = Vec::new();
                for (b, row) in wave.chunks_exact(samples).enumerate() {
                    let f = stem(&w, row, layer_norm);
                    let valid = if mode == WaveformMask::RightPadded {
                        STEM.into_iter()
                            .fold(valid_samples[b], |n, (_, k, s)| 1 + (n - k) / s)
                    } else {
                        f.len()
                    };
                    expected_hidden.extend(
                        encoder(&w, &f, valid, kernel, legacy, false)
                            .into_iter()
                            .flatten(),
                    );
                    expected_features.extend(f.into_iter().flatten());
                }
                for (name, actual, expected) in [
                    ("last_hidden_state", hidden, expected_hidden),
                    ("extract_features", features, expected_features),
                ] {
                    for (i, (a, b)) in actual.to_vec_f32().into_iter().zip(expected).enumerate() {
                        assert!(
                            (a - b).abs() < 5e-4,
                            "{class} {name}[{i}] ({mode:?}, kernel {kernel}): Native={a} scalar={b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn waveform_classifiers_match_raw_tap_mixing_and_masked_mean() {
    let samples = 17;
    let wave: Vec<_> = (0..2 * samples)
        .map(|i| (i as f32 * 0.39).sin() - (i as f32 * 0.13).cos() * 0.21)
        .collect();
    let valid_samples = [9, samples];
    let keep: Vec<i64> = valid_samples
        .iter()
        .flat_map(|&n| (0..samples).map(move |i| i64::from(i < n)))
        .collect();
    for (family, class, pooled, weighted, pre) in [
        (
            "wav2vec2",
            "Wav2Vec2ForSequenceClassification",
            true,
            false,
            false,
        ),
        (
            "hubert",
            "HubertForSequenceClassification",
            true,
            true,
            true,
        ),
        (
            "wav2vec2",
            "Wav2Vec2ForAudioFrameClassification",
            false,
            true,
            false,
        ),
        (
            "data2vec-audio",
            "Data2VecAudioForSequenceClassification",
            true,
            true,
            false,
        ),
        (
            "data2vec-audio",
            "Data2VecAudioForAudioFrameClassification",
            false,
            false,
            false,
        ),
        ("wavlm", "WavLMForSequenceClassification", true, true, true),
        (
            "wavlm",
            "WavLMForAudioFrameClassification",
            false,
            false,
            false,
        ),
        (
            "unispeech",
            "UniSpeechForSequenceClassification",
            true,
            true,
            true,
        ),
        (
            "unispeech-sat",
            "UniSpeechSatForSequenceClassification",
            true,
            false,
            false,
        ),
        (
            "unispeech-sat",
            "UniSpeechSatForAudioFrameClassification",
            false,
            true,
            false,
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut cfg = config(true, 4, true);
        cfg["model_type"] = json!(family);
        cfg["architectures"] = json!([class]);
        cfg["do_stable_layer_norm"] = json!(pre);
        cfg["use_weighted_layer_sum"] = json!(weighted);
        cfg["classifier_proj_size"] = json!(FEATURES);
        cfg["id2label"] = json!({"0":"one","1":"two","2":"three"});
        cfg["label2id"] = json!({"one":0,"two":1,"three":2});
        cfg["problem_type"] = json!("single_label_classification");
        unispeech_training_metadata(&mut cfg, family);
        let mut w = if family == "data2vec-audio" {
            stacked_fixture(&mut cfg, 4, true)
        } else if family == "wavlm" {
            relative_fixture(&mut cfg, 1)
        } else {
            fixture(true, 4, true, false)
        };
        let namespace = family.replace('-', "_");
        if weighted {
            w.insert(
                "layer_weights".into(),
                SourceTensor {
                    shape: vec![2],
                    values: vec![-0.41, 0.73],
                },
            );
        }
        let mut affine = |name: &str, output: usize, input: usize| {
            for (suffix, shape) in [("weight", vec![output, input]), ("bias", vec![output])] {
                w.insert(
                    format!("{name}.{suffix}"),
                    SourceTensor {
                        values: (0..shape.iter().product())
                            .map(|i| ((i * 13 + 19) % 31) as f32 * 0.047 - 0.47)
                            .collect(),
                        shape,
                    },
                );
            }
        };
        if pooled {
            affine("projector", FEATURES, HIDDEN);
        }
        let labels = 3;
        affine("classifier", labels, if pooled { FEATURES } else { HIDDEN });
        write_mapped_checkpoint(
            root.path(),
            &w,
            &cfg,
            |name| {
                Some(
                    if name == "layer_weights"
                        || name.starts_with("projector.")
                        || name.starts_with("classifier.")
                    {
                        name.to_owned()
                    } else {
                        format!("{namespace}.{name}")
                    },
                )
            },
            &[],
        );
        for mode in [WaveformMask::Unmasked, WaveformMask::RightPadded] {
            let imported = import_waveform_classification_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
                mode,
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
            assert_eq!(imported.num_labels, labels);
            assert_eq!(imported.per_frame, !pooled);
            assert_eq!(imported.graph.opset_import(""), Some(29));
            assert!(
                imported
                    .graph
                    .nodes()
                    .values()
                    .all(|n| n.is_default_domain())
            );
            let bytes = fs::read(root.path().join("model.safetensors")).unwrap();
            let body = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            let header: Value = serde_json::from_slice(&bytes[8..body]).unwrap();
            for key in [
                "layer_weights",
                "projector.weight",
                "classifier.weight",
                "classifier.bias",
            ] {
                let bound = imported.weights.named_initializer(key);
                let Some(tensor) = w.get(key) else {
                    assert!(bound.is_none());
                    continue;
                };
                let bound = bound.unwrap();
                let (_, offset, len) = imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .unwrap();
                assert_eq!(
                    (offset, len),
                    (
                        body + header[key]["data_offsets"][0].as_u64().unwrap() as usize,
                        tensor.values.len() * 4
                    ),
                );
            }
            let expected: Vec<_> = wave
                .chunks_exact(samples)
                .zip(valid_samples)
                .flat_map(|(row, valid)| {
                    let valid = if mode == WaveformMask::Unmasked {
                        samples
                    } else {
                        valid
                    };
                    let valid = imported.geometry.frames(valid).unwrap();
                    let x = encoder(&w, &stem(&w, row, true), valid, 4, false, pre);
                    if pooled {
                        let mut mean = vec![0.; FEATURES];
                        for frame in &x[..valid] {
                            for (a, b) in mean.iter_mut().zip(linear(&w, "projector", frame)) {
                                *a += b;
                            }
                        }
                        mean.iter_mut().for_each(|n| *n /= valid as f32);
                        linear(&w, "classifier", &mean)
                    } else {
                        x.iter()
                            .flat_map(|frame| linear(&w, "classifier", frame))
                            .collect()
                    }
                })
                .collect();
            let frames = imported.geometry.frames(samples).unwrap();
            let input = Tensor::from_f32(&[2, samples], &wave).unwrap();
            let mask = Tensor::from_i64(&[2, samples], &keep).unwrap();
            let mut feeds = vec![("input_values", &input)];
            if mode == WaveformMask::RightPadded {
                feeds.push(("attention_mask", &mask));
            }
            for opt in ["none", "all"] {
                let mut session = InferenceSession::builder()
                    .model_graph(
                        super::quality::checked(imported.graph.clone()),
                        imported.weights.clone(),
                    )
                    .execution_provider(crate::cpu_for_test(opt))
                    .build()
                    .unwrap();
                let out = session.run(&feeds).unwrap();
                assert_eq!(out.len(), 1);
                assert_eq!(
                    out[0].shape,
                    if pooled {
                        vec![2, labels]
                    } else {
                        vec![2, frames, labels]
                    }
                );
                let actual = out[0].to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (a, b)) in actual.into_iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{class} {mode:?} {opt} logits[{i}]: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn weighted_waveform_classifier_requires_the_original_counted_taps() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(false, 4, false);
    cfg["architectures"] = json!(["Wav2Vec2ForAudioFrameClassification"]);
    cfg["use_weighted_layer_sum"] = json!(true);
    let w = fixture(false, 4, false, false);
    write_mapped_checkpoint(
        root.path(),
        &w,
        &cfg,
        |name| Some(format!("wav2vec2.{name}")),
        &[
            ("classifier.weight", &[2, HIDDEN], &[0.; 2 * HIDDEN]),
            ("classifier.bias", &[2], &[0.; 2]),
            ("layer_weights", &[1], &[1.]),
        ],
    );
    let Err(err) = import_waveform_classification_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        WaveformMask::Unmasked,
    ) else {
        panic!("must reject incomplete layer weights")
    };
    assert!(format!("{err:#}").contains("layer_weights"));
}

#[test]
fn waveform_ctc_logits_match_scalar_post_and_pre_norm_backbones() {
    let samples = 17;
    let wave: Vec<_> = (0..2 * samples)
        .map(|i| (i as f32 * 0.41).sin() + 0.2 * (i as f32 * 0.13).cos())
        .collect();
    let valid_samples = [13, samples];
    let keep: Vec<i64> = valid_samples
        .iter()
        .flat_map(|&n| (0..samples).map(move |i| i64::from(i < n)))
        .collect();
    for (family, class, pre) in [
        ("wav2vec2", "Wav2Vec2ForCTC", false),
        ("hubert", "HubertForCTC", true),
        ("data2vec-audio", "Data2VecAudioForCTC", false),
        ("wavlm", "WavLMForCTC", false),
        ("unispeech", "UniSpeechForCTC", false),
        ("unispeech-sat", "UniSpeechSatForCTC", true),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut cfg = config(true, 4, true);
        cfg["model_type"] = json!(family);
        cfg["architectures"] = json!([class]);
        cfg["do_stable_layer_norm"] = json!(pre);
        cfg["vocab_size"] = json!(LABELS);
        cfg["pad_token_id"] = json!(4);
        unispeech_training_metadata(&mut cfg, family);
        let mut w = if family == "data2vec-audio" {
            stacked_fixture(&mut cfg, 4, true)
        } else if family == "wavlm" {
            relative_fixture(&mut cfg, 1)
        } else {
            fixture(true, 4, true, false)
        };
        if family == "hubert" {
            cfg["feat_proj_layer_norm"] = json!(false);
            w.remove("feature_projection.layer_norm.weight").unwrap();
            w.remove("feature_projection.layer_norm.bias").unwrap();
        }

        w.insert(
            "lm_head.weight".into(),
            SourceTensor {
                shape: vec![LABELS, HIDDEN],
                values: (0..LABELS * HIDDEN)
                    .map(|i| ((i * 13 + 19) % 31) as f32 * 0.03 - 0.4)
                    .collect(),
            },
        );
        w.insert(
            "lm_head.bias".into(),
            SourceTensor {
                shape: vec![LABELS],
                values: (0..LABELS).map(|i| i as f32 * 0.083 - 0.2).collect(),
            },
        );
        let namespace = family.replace('-', "_");
        let source_key = |name: &str| {
            if name.starts_with("lm_head.") {
                name.to_owned()
            } else {
                format!("{namespace}.{name}")
            }
        };
        write_mapped_checkpoint(root.path(), &w, &cfg, |name| Some(source_key(name)), &[]);
        let imported = import_waveform_ctc_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            WaveformMask::RightPadded,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!((imported.vocab_size, imported.blank_token_id), (LABELS, 4));
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        let bytes = fs::read(root.path().join("model.safetensors")).unwrap();
        let body = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[8..body]).unwrap();
        for (role, data) in &w {
            let key = source_key(role);
            let bound = imported.weights.named_initializer(&key);
            if role == "masked_spec_embed" {
                assert!(bound.is_none());
                continue;
            }
            let bound = bound.unwrap_or_else(|| panic!("missing {key}"));
            let (_, offset, len) = imported
                .weights
                .external_mmap_provenance(bound.weight())
                .unwrap();
            assert_eq!(
                offset,
                body + header[&key]["data_offsets"][0].as_u64().unwrap() as usize
            );
            assert_eq!(len, data.values.len() * 4);
            assert_eq!(bound.weight().dims(), data.shape);
        }
        let expected: Vec<_> = wave
            .chunks_exact(samples)
            .zip(valid_samples)
            .flat_map(|(row, valid)| {
                let features = stem(&w, row, true);
                let frames = imported.geometry.frames(valid).unwrap();
                encoder(&w, &features, frames, 4, false, pre)
                    .iter()
                    .flat_map(|frame| linear(&w, "lm_head", frame))
                    .collect::<Vec<_>>()
            })
            .collect();
        let input = Tensor::from_f32(&[2, samples], &wave).unwrap();
        let mask = Tensor::from_i64(&[2, samples], &keep).unwrap();
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(
                    super::quality::checked(imported.graph.clone()),
                    imported.weights.clone(),
                )
                .execution_provider(crate::cpu_for_test(opt))
                .build()
                .unwrap();
            assert_eq!(session.outputs().len(), 1);
            assert_eq!(session.outputs()[0].name, "logits");
            let actual = session
                .run(&[("input_values", &input), ("attention_mask", &mask)])
                .unwrap();
            assert_eq!(
                actual[0].shape,
                [2, imported.geometry.frames(samples).unwrap(), LABELS]
            );
            assert_eq!(actual[0].to_vec_f32().len(), expected.len());
            for (i, (a, b)) in actual[0]
                .to_vec_f32()
                .into_iter()
                .zip(&expected)
                .enumerate()
            {
                assert!(
                    (a - b).abs() < 5e-4,
                    "{class} {opt} logits[{i}]: Native={a} scalar={b}"
                );
            }
        }
    }
}

#[test]
fn unispeech_sat_retains_the_original_specaugment_role_at_zero_mask_probability() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(false, 4, false);
    cfg["model_type"] = json!("unispeech-sat");
    cfg["architectures"] = json!(["UniSpeechSatModel"]);
    unispeech_training_metadata(&mut cfg, "unispeech-sat");
    let mut weights = fixture(false, 4, false, false);
    weights.remove("masked_spec_embed").unwrap();
    write(root.path(), &weights, &cfg);
    let Err(err) = import_unispeech_sat_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        WaveformMask::Unmasked,
    ) else {
        panic!("zero-mask UniSpeech-SAT configs still declare the original SpecAugment tensor");
    };
    assert!(format!("{err:#}").contains("masked_spec_embed"), "{err:#}");
}

const SEW_UP: &str = "encoder.upsample.projection";

fn sew_fixture(factor: usize, kernel: usize, identity: bool) -> Weights {
    let mut w = fixture(true, kernel, true, false);
    if identity {
        let last = "feature_extractor.conv_layers.1";
        let weight = w.get_mut(&format!("{last}.conv.weight")).unwrap();
        weight.shape[0] = HIDDEN;
        weight.values.extend([0.13, -0.07, 0.19, 0.02, -0.31, 0.27]);
        for (name, value) in [
            (format!("{last}.conv.bias"), -0.19),
            (format!("{last}.layer_norm.weight"), 1.15),
            (format!("{last}.layer_norm.bias"), 0.14),
            ("feature_projection.layer_norm.weight".into(), 1.13),
            ("feature_projection.layer_norm.bias".into(), 0.12),
        ] {
            let tensor = w.get_mut(&name).unwrap();
            tensor.shape[0] = HIDDEN;
            tensor.values.push(value);
        }
        w.remove("feature_projection.projection.weight").unwrap();
        w.remove("feature_projection.projection.bias").unwrap();
    }
    sew_affine(&mut w, SEW_UP, HIDDEN * factor, HIDDEN);
    w
}

fn sew_affine(w: &mut Weights, name: &str, output: usize, input: usize) {
    for (suffix, shape) in [("weight", vec![output, input]), ("bias", vec![output])] {
        let values = (0..shape.iter().product())
            .map(|i| ((i * 13 + 19) % 31) as f32 * 0.051 - 0.53)
            .collect();
        w.insert(format!("{name}.{suffix}"), SourceTensor { shape, values });
    }
}

fn sew_key(name: &str, task_head: bool) -> String {
    if name == "layer_weights"
        || ["lm_head.", "projector.", "classifier."]
            .iter()
            .any(|stem| name.starts_with(stem))
    {
        return name.into();
    }
    let name = name
        .replace("feature_projection.layer_norm.", "layer_norm.")
        .replace("feature_projection.projection.", "feature_projection.");
    if task_head {
        format!("sew.{name}")
    } else {
        name
    }
}

fn sew_short_input(
    w: &Weights,
    samples: &[f32],
    valid: usize,
    factor: usize,
    kernel: usize,
) -> (Vec<Vec<f32>>, usize) {
    let features = stem(w, samples, true);
    let mut x = if w.contains_key("feature_projection.projection.weight") {
        features
            .iter()
            .map(|f| linear(w, "feature_projection.projection", f))
            .collect()
    } else {
        features
    };
    for row in &mut x[valid..] {
        row.fill(0.);
    }
    let position = weight_normalized_position(w, &x, kernel, false);
    let short: Vec<_> = x
        .chunks_exact(factor)
        .zip(position.iter().step_by(factor))
        .map(|(rows, pos)| {
            let sum: Vec<_> = pos
                .iter()
                .enumerate()
                .map(|(c, p)| rows.iter().map(|x| x[c]).sum::<f32>() / factor as f32 + p)
                .collect();
            if w.contains_key("encoder.layer_norm.weight") {
                norm(w, "encoder.layer_norm", &sum, EPS)
            } else {
                sum
            }
        })
        .collect();
    (short, x.len())
}

fn sew_restore(w: &Weights, short: Vec<Vec<f32>>, length: usize) -> Vec<Vec<f32>> {
    if w.contains_key("layer_weights") {
        return short;
    }
    let mut restored: Vec<_> = short
        .iter()
        .flat_map(|row| {
            linear(w, SEW_UP, row)
                .chunks_exact(HIDDEN)
                .map(|chunk| chunk.iter().copied().map(gelu_exact).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        })
        .collect();
    restored.resize_with(length, || vec![0.; HIDDEN]);
    restored
}

fn sew_oracle(
    w: &Weights,
    samples: &[f32],
    valid: usize,
    factor: usize,
    kernel: usize,
) -> Vec<Vec<f32>> {
    let (short, length) = sew_short_input(w, samples, valid, factor, kernel);
    let visible = valid.div_ceil(factor).min(short.len());
    sew_restore(w, scalar_attention_ffn(w, short, visible, false), length)
}

#[test]
fn sew_restores_tail_and_classifies_source_weighted_taps() {
    let samples = 29;
    let lengths = [17, samples];
    let wave: Vec<_> = (0..2 * samples)
        .map(|i| (i as f32 * 0.37).sin() + 0.3 * (i as f32 * 0.33).cos())
        .collect();
    let keep: Vec<i64> = lengths
        .iter()
        .flat_map(|&n| (0..samples).map(move |i| i64::from(i < n)))
        .collect();
    let input = Tensor::from_f32(&[2, samples], &wave).unwrap();
    let mask = Tensor::from_i64(&[2, samples], &keep).unwrap();
    for (class, factor, kernel, identity, weighted) in [
        ("SEWModel", 3, 3, true, false),
        ("SEWModel", 1, 4, false, false),
        ("SEWForCTC", 2, 4, false, false),
        ("SEWForSequenceClassification", 2, 4, false, false),
        ("SEWForSequenceClassification", 2, 4, false, true),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut cfg = config(true, kernel, true);
        cfg["model_type"] = json!("sew");
        cfg["architectures"] = json!([class]);
        cfg["feature_extractor_type"] = json!("Wav2Vec2FeatureExtractor");
        cfg["squeeze_factor"] = json!(factor);
        if identity {
            cfg["conv_dim"][1] = json!(HIDDEN);
        }
        let mut w = sew_fixture(factor, kernel, identity);
        let (base, ctc) = (class == "SEWModel", class == "SEWForCTC");
        if ctc {
            cfg["vocab_size"] = json!(LABELS);
            cfg["pad_token_id"] = json!(1);
            sew_affine(&mut w, "lm_head", LABELS, HIDDEN);
        } else if !base {
            cfg["classifier_proj_size"] = json!(FEATURES);
            cfg["use_weighted_layer_sum"] = json!(weighted);
            sew_affine(&mut w, "projector", FEATURES, HIDDEN);
            sew_affine(&mut w, "classifier", 2, FEATURES);
            if weighted {
                w.insert(
                    "layer_weights".into(),
                    SourceTensor {
                        shape: vec![2],
                        values: vec![-0.4, 0.72],
                    },
                );
            }
        }
        write_mapped_checkpoint(
            root.path(),
            &w,
            &cfg,
            |name| Some(sew_key(name, !base)),
            &[],
        );
        for mode in [WaveformMask::RightPadded, WaveformMask::Unmasked] {
            let admission = Arc::new(Admission);
            let opts = ImportOptions::default();
            let (graph, weights, geometry) = if base {
                let model = import_sew_checkpoint(root.path(), admission, opts, mode)
                    .unwrap_or_else(|e| panic!("{e:#}"));
                (model.graph, model.weights, model.geometry)
            } else if ctc {
                let model = import_waveform_ctc_checkpoint(root.path(), admission, opts, mode)
                    .unwrap_or_else(|e| panic!("{e:#}"));
                assert_eq!((model.vocab_size, model.blank_token_id), (LABELS, 1));
                (model.graph, model.weights, model.geometry)
            } else {
                let model =
                    import_waveform_classification_checkpoint(root.path(), admission, opts, mode)
                        .unwrap_or_else(|e| panic!("{e:#}"));
                assert_eq!(model.num_labels, 2);
                assert!(!model.per_frame);
                (model.graph, model.weights, model.geometry)
            };
            assert_eq!(geometry.minimum_samples(2), 5 + 4 * (factor - 1));
            assert_eq!(graph.opset_import(""), Some(29));
            assert!(graph.nodes().values().all(|node| node.is_default_domain()));
            let key = sew_key(&format!("{SEW_UP}.weight"), !base);
            let init = weights.named_initializer(&key);
            if weighted {
                assert!(init.is_none(), "raw taps must bypass upsampling");
            } else {
                let w = init.unwrap();
                assert_eq!(w.weight().dims(), [HIDDEN * factor, HIDDEN]);
                assert!(weights.external_mmap_provenance(w.weight()).is_some());
            }
            let expected: Vec<_> = wave
                .chunks_exact(samples)
                .zip(lengths)
                .flat_map(|(row, valid)| {
                    let valid = geometry
                        .frames(if mode == WaveformMask::RightPadded {
                            valid
                        } else {
                            samples
                        })
                        .unwrap();
                    let rows = sew_oracle(&w, row, valid, factor, kernel);
                    if base {
                        if !rows.len().is_multiple_of(factor) {
                            assert_eq!(rows.last().unwrap(), &vec![0.; HIDDEN]);
                        }
                        rows.into_iter().flatten().collect()
                    } else if ctc {
                        rows.iter()
                            .flat_map(|row| linear(&w, "lm_head", row))
                            .collect()
                    } else {
                        let mut sum = [0.; FEATURES];
                        let count = valid.min(rows.len());
                        for row in &rows[..count] {
                            for (a, b) in sum.iter_mut().zip(linear(&w, "projector", row)) {
                                *a += b / count as f32;
                            }
                        }
                        linear(&w, "classifier", &sum)
                    }
                })
                .collect();
            let mut feeds = vec![("input_values", &input)];
            if mode == WaveformMask::RightPadded {
                feeds.push(("attention_mask", &mask));
            }
            let f = geometry.frames(samples).unwrap();
            let shape = if base {
                vec![2, f, HIDDEN]
            } else if ctc {
                vec![2, f, LABELS]
            } else {
                vec![2, 2]
            };
            for opt in ["none", "all"] {
                let mut session = InferenceSession::builder()
                    .model_graph(super::quality::checked(graph.clone()), weights.clone())
                    .execution_provider(crate::cpu_for_test(opt))
                    .build()
                    .unwrap();
                assert_eq!(
                    session.outputs()[0].name,
                    if base { "last_hidden_state" } else { "logits" }
                );
                let actual = session.run(&feeds).unwrap();
                let [output] = actual.as_slice() else {
                    panic!("expected one SEW output")
                };
                assert_eq!(output.shape, shape);
                let values = output.to_vec_f32();
                assert_eq!(values.len(), expected.len());
                for (i, (&a, &b)) in values.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{class} {weighted} {mode:?} {opt} {i}: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn sew_rejects_zero_squeeze_or_missing_upsample_weights() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(true, 4, true);
    cfg["model_type"] = json!("sew");
    cfg["architectures"] = json!(["SEWModel"]);
    let mut w = sew_fixture(2, 4, false);
    w.remove(&format!("{SEW_UP}.weight")).unwrap();
    for (factor, expected) in [(0, "squeeze_factor"), (2, SEW_UP)] {
        cfg["squeeze_factor"] = json!(factor);
        write_mapped_checkpoint(
            root.path(),
            &w,
            &cfg,
            |name| Some(sew_key(name, false)),
            &[],
        );
        let Err(err) = import_sew_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            WaveformMask::Unmasked,
        ) else {
            panic!("invalid SEW squeeze dimensions or missing original upsample must fail");
        };
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
}

const SEWD_EPS: f32 = 0.031;
const SEWD_TABLE: &str = "encoder.encoder.rel_embeddings.weight";
const SEWD_NORM: &str = "encoder.encoder.LayerNorm";
const SEWD_CONV: &str = "encoder.encoder.conv";

fn sewd_key(name: &str, headed: bool) -> String {
    let name = if let Some((index, role)) = name
        .strip_prefix("encoder.layers.")
        .and_then(|path| path.split_once('.'))
    {
        let aliases = [
            ("attention.q_proj.", "attention.self.query_proj."),
            ("attention.k_proj.", "attention.self.key_proj."),
            ("attention.v_proj.", "attention.self.value_proj."),
            ("attention.pos_key_proj.", "attention.self.pos_key_proj."),
            (
                "attention.pos_query_proj.",
                "attention.self.pos_query_proj.",
            ),
            ("attention.out_proj.", "attention.output.dense."),
            ("layer_norm.", "attention.output.LayerNorm."),
            ("feed_forward.intermediate_dense.", "intermediate.dense."),
            ("feed_forward.output_dense.", "output.dense."),
            ("final_layer_norm.", "output.LayerNorm."),
        ];
        let role = aliases
            .iter()
            .find_map(|(old, new)| {
                role.strip_prefix(old)
                    .map(|suffix| format!("{new}{suffix}"))
            })
            .unwrap();
        format!("encoder.encoder.layer.{index}.{role}")
    } else {
        name.into()
    };
    sew_key(&name, headed).replacen("sew.", "sew_d.", 1)
}

fn sewd_block(
    w: &Weights,
    short: &[Vec<f32>],
    layer: usize,
    valid: usize,
    buckets: Option<usize>,
    c2p: bool,
    p2c: bool,
) -> Vec<Vec<f32>> {
    let span = buckets.unwrap_or(7);
    let embeddings: Vec<Vec<f32>> = w[SEWD_TABLE]
        .values
        .chunks_exact(HIDDEN)
        .map(|r| {
            if w.contains_key(&format!("{SEWD_NORM}.weight")) {
                norm(w, SEWD_NORM, r, SEWD_EPS)
            } else {
                r.to_vec()
            }
        })
        .collect();
    let stem = format!("encoder.layers.{layer}");
    let projection = |role: &str, rows: &[Vec<f32>]| {
        rows.iter()
            .map(|r| linear(w, &format!("{stem}.attention.{role}_proj"), r))
            .collect::<Vec<_>>()
    };
    let (q, k, v) = (
        projection("q", short),
        projection("k", short),
        projection("v", short),
    );
    let use_pos = |role, fallback| {
        let role = if w.contains_key(&format!("{stem}.attention.{role}_proj.weight")) {
            role
        } else {
            fallback
        };
        projection(role, &embeddings)
    };
    let (pkey, pquery) = (use_pos("pos_key", "k"), use_pos("pos_query", "q"));
    let width = HIDDEN / HEADS;
    let scale = (width as f32 * (1 + usize::from(c2p) + usize::from(p2c)) as f32).sqrt();
    let bin = |i: usize, j: usize| {
        let delta = i as i64 - j as i64;
        let bucket = if let Some(b) = buckets {
            let mid = (b / 2) as i64;
            if delta.abs() <= mid {
                delta
            } else {
                let fraction = (delta.abs() as f32 / mid as f32).ln() / (6. / mid as f32).ln();
                delta.signum() * (mid + (fraction * (mid - 1) as f32).ceil() as i64)
            }
        } else {
            delta
        };
        (bucket + span as i64).clamp(0, 2 * span as i64 - 1) as usize
    };
    short
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut context = [0.; HIDDEN];
            for (h, result) in context.chunks_exact_mut(width).enumerate() {
                let range = h * width..(h + 1) * width;
                let score: Vec<_> = (0..valid)
                    .map(|j| {
                        let index = bin(i, j);
                        let mut s = range
                            .clone()
                            .map(|d| q[i][d] * (k[j][d] / scale))
                            .sum::<f32>();
                        if c2p {
                            s += range.clone().map(|d| q[i][d] * pkey[index][d]).sum::<f32>()
                                / scale;
                        }
                        if p2c {
                            s += range
                                .clone()
                                .map(|d| k[j][d] * pquery[index][d])
                                .sum::<f32>()
                                / scale;
                        }
                        s
                    })
                    .collect();
                let max = score.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ratios: Vec<_> = score.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = ratios.iter().sum();
                for (lane, result) in range.zip(result) {
                    *result = v
                        .iter()
                        .zip(&ratios)
                        .map(|(v, p)| v[lane] * (p / sum))
                        .sum();
                }
            }
            let attended = linear(w, &format!("{stem}.attention.out_proj"), &context);
            let x = norm(
                w,
                &format!("{stem}.layer_norm"),
                &super::add(row, &attended),
                SEWD_EPS,
            );
            let inner: Vec<_> = linear(w, &format!("{stem}.feed_forward.intermediate_dense"), &x)
                .into_iter()
                .map(gelu_exact)
                .collect();
            let projected = linear(w, &format!("{stem}.feed_forward.output_dense"), &inner);
            norm(
                w,
                &format!("{stem}.final_layer_norm"),
                &super::add(&x, &projected),
                SEWD_EPS,
            )
        })
        .collect()
}

fn sewd_oracle(
    w: &Weights,
    mut short: Vec<Vec<f32>>,
    valid: usize,
    buckets: Option<usize>,
    c2p: bool,
    p2c: bool,
) -> Vec<Vec<f32>> {
    let mut taps = vec![short.clone()];
    let layers = (0..)
        .take_while(|i| w.contains_key(&format!("encoder.layers.{i}.layer_norm.weight")))
        .count();
    for i in 0..layers {
        let block = sewd_block(w, &short, i, valid, buckets, c2p, p2c);
        taps.push(block.clone());
        if i == 0
            && let Some(kernel) = w.get(&format!("{SEWD_CONV}.conv.weight"))
        {
            let conv = conv(
                &short,
                kernel,
                w.get(&format!("{SEWD_CONV}.conv.bias")),
                GROUPS,
                1,
                1,
            );
            short = block
                .iter()
                .zip(conv)
                .enumerate()
                .map(|(pos, (row, convolved))| {
                    if pos >= valid {
                        vec![0.; HIDDEN]
                    } else {
                        let branch: Vec<_> = convolved.into_iter().map(f32::tanh).collect();
                        norm(
                            w,
                            &format!("{SEWD_CONV}.LayerNorm"),
                            &super::add(row, &branch),
                            SEWD_EPS,
                        )
                    }
                })
                .collect();
        } else {
            short = block;
        }
    }
    if let Some(weights) = w.get("layer_weights") {
        let weights: Vec<_> = weights.values.iter().map(|x| x.exp()).collect();
        let total: f32 = weights.iter().sum();
        for (i, sum) in short.iter_mut().enumerate() {
            sum.fill(0.);
            for (rows, weight) in taps.iter().zip(&weights) {
                for (s, x) in sum.iter_mut().zip(&rows[i]) {
                    *s += x * weight / total;
                }
            }
        }
    }
    short
}

fn sewd_separate_convolution(w: &mut Weights, layers: usize, c2p: bool, p2c: bool) {
    for i in 1..layers {
        let duplicated: Vec<_> = w
            .iter()
            .filter_map(|(name, tensor)| {
                name.strip_prefix("encoder.layers.0.").map(|role| {
                    (
                        format!("encoder.layers.{i}.{role}"),
                        SourceTensor {
                            shape: tensor.shape.clone(),
                            values: tensor.values.iter().map(|x| 0.83 * x - 0.07).collect(),
                        },
                    )
                })
            })
            .collect();
        w.extend(duplicated);
    }
    for i in 0..layers {
        for (enabled, suffix) in [(c2p, "pos_key"), (p2c, "pos_query")] {
            if enabled {
                let name = format!("encoder.layers.{i}.attention.{suffix}_proj");
                sew_affine(w, &name, HIDDEN, HIDDEN);
                let scale = if suffix == "pos_key" { -0.8 } else { 1.12 };
                for value in &mut w.get_mut(&format!("{name}.weight")).unwrap().values {
                    *value *= scale + i as f32 * 0.2;
                }
            }
        }
    }
    for (role, shape, center) in [
        ("conv.weight", vec![HIDDEN, HIDDEN / GROUPS, 3], 0.),
        ("conv.bias", vec![HIDDEN], 0.),
        ("LayerNorm.weight", vec![HIDDEN], 1.),
        ("LayerNorm.bias", vec![HIDDEN], 0.),
    ] {
        let values = (0..shape.iter().product())
            .map(|i| center + ((i * 13 + 19) % 31) as f32 * 0.056 - 0.67)
            .collect();
        w.insert(
            format!("{SEWD_CONV}.{role}"),
            SourceTensor { shape, values },
        );
    }
}

#[test]
fn sewd_preserves_signed_relative_scores_and_key_only_visibility() {
    let samples = 69;
    let lengths = [25, samples];
    let wave: Vec<_> = (0..2 * samples)
        .map(|i| (i as f32 * 0.37).sin() + 0.3 * (i as f32 * 0.33).cos())
        .collect();
    let keep: Vec<i64> = lengths
        .iter()
        .flat_map(|&n| (0..samples).map(move |i| i64::from(i < n)))
        .collect();
    let input = Tensor::from_f32(&[2, samples], &wave).unwrap();
    let mask = Tensor::from_i64(&[2, samples], &keep).unwrap();
    for (class, buckets, c2p, p2c, normalize, variant, layers) in [
        ("SEWDModel", Some(4), true, true, true, false, 1),
        ("SEWDForCTC", None, true, false, false, true, 1),
        (
            "SEWDForSequenceClassification",
            Some(4),
            false,
            true,
            true,
            true,
            2,
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut cfg = config(true, 4, true);
        cfg["model_type"] = json!("sew-d");
        cfg["architectures"] = json!([class]);
        cfg["feature_extractor_type"] = json!("Wav2Vec2FeatureExtractor");
        cfg["feature_layer_norm_eps"] = json!(EPS);
        cfg["layer_norm_eps"] = json!(SEWD_EPS);
        cfg["num_hidden_layers"] = json!(layers);
        cfg["max_position_embeddings"] = json!(7);
        cfg["position_buckets"] = json!(buckets.map_or(-1, |n| n as i64));
        cfg["pos_att_type"] = json!(
            [c2p.then_some("c2p"), p2c.then_some("p2c")]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
        );
        cfg["norm_rel_ebd"] = json!(if normalize { "layer_norm" } else { "none" });
        let mut w = sew_fixture(2, 4, false);
        w.remove("encoder.layer_norm.weight").unwrap();
        w.remove("encoder.layer_norm.bias").unwrap();
        let rows = 2 * buckets.unwrap_or(7);
        w.insert(
            SEWD_TABLE.into(),
            SourceTensor {
                shape: vec![rows, HIDDEN],
                values: (0..rows * HIDDEN)
                    .map(|i| ((i * 13 + 19) % 31) as f32 * 0.056 - 0.67)
                    .collect(),
            },
        );
        if normalize {
            for (suffix, values) in [
                ("weight", vec![0.88, 1.21, 0.93, 1.1]),
                ("bias", vec![0.02, -0.03, 0.07, 0.1]),
            ] {
                w.insert(
                    format!("{SEWD_NORM}.{suffix}"),
                    SourceTensor {
                        shape: vec![HIDDEN],
                        values,
                    },
                );
            }
        }
        if variant {
            cfg["share_att_key"] = json!(false);
            cfg["conv_kernel_size"] = json!(3);
            cfg["conv_groups"] = json!(GROUPS);
            sewd_separate_convolution(&mut w, layers, c2p, p2c);
        }
        let (base, ctc) = (class == "SEWDModel", class == "SEWDForCTC");
        if ctc {
            cfg["vocab_size"] = json!(LABELS);
            sew_affine(&mut w, "lm_head", LABELS, HIDDEN);
        } else if !base {
            cfg["classifier_proj_size"] = json!(FEATURES);
            cfg["use_weighted_layer_sum"] = json!(true);
            sew_affine(&mut w, "projector", FEATURES, HIDDEN);
            sew_affine(&mut w, "classifier", 2, FEATURES);
            w.insert(
                "layer_weights".into(),
                SourceTensor {
                    shape: vec![3],
                    values: vec![-0.4, 0.72, 0.2],
                },
            );
        }
        write_mapped_checkpoint(
            root.path(),
            &w,
            &cfg,
            |name| Some(sewd_key(name, !base)),
            &[],
        );
        let admission = Arc::new(Admission);
        let opts = ImportOptions::default();
        let mode = WaveformMask::RightPadded;
        let (graph, weights, geometry) = if base {
            let model = import_sew_d_checkpoint(root.path(), admission, opts, mode)
                .unwrap_or_else(|e| panic!("{e:#}"));
            (model.graph, model.weights, model.geometry)
        } else if ctc {
            let model = import_waveform_ctc_checkpoint(root.path(), admission, opts, mode)
                .unwrap_or_else(|e| panic!("{e:#}"));
            (model.graph, model.weights, model.geometry)
        } else {
            let model =
                import_waveform_classification_checkpoint(root.path(), admission, opts, mode)
                    .unwrap_or_else(|e| panic!("{e:#}"));
            (model.graph, model.weights, model.geometry)
        };
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|n| n.is_default_domain()));
        let table = weights
            .named_initializer(&sewd_key(SEWD_TABLE, !base))
            .unwrap();
        assert_eq!(table.weight().dims(), [rows, HIDDEN]);
        assert!(weights.external_mmap_provenance(table.weight()).is_some());
        if variant {
            let term = if c2p { "pos_key" } else { "pos_query" };
            for key in [
                format!("encoder.layers.0.attention.{term}_proj.weight"),
                format!("{SEWD_CONV}.conv.weight"),
            ] {
                let initializer = weights
                    .named_initializer(&sewd_key(&key, !base))
                    .unwrap_or_else(|| panic!("{class} is missing the original {key} initializer"));
                assert!(
                    weights
                        .external_mmap_provenance(initializer.weight())
                        .is_some()
                );
            }
        }
        let expected: Vec<_> = wave
            .chunks_exact(samples)
            .zip(lengths)
            .flat_map(|(row, valid)| {
                let valid = geometry.frames(valid).unwrap();
                let (short, full) = sew_short_input(&w, row, valid, 2, 4);
                let visible = valid.div_ceil(2).min(short.len());
                let short = sewd_oracle(&w, short, visible, buckets, c2p, p2c);
                let rows = sew_restore(&w, short, full);
                if base {
                    rows.into_iter().flatten().collect()
                } else if ctc {
                    rows.iter()
                        .flat_map(|row| linear(&w, "lm_head", row))
                        .collect()
                } else {
                    let count = valid.min(rows.len());
                    let mut mean = [0.; FEATURES];
                    for row in &rows[..count] {
                        for (x, y) in mean.iter_mut().zip(linear(&w, "projector", row)) {
                            *x += y / count as f32;
                        }
                    }
                    linear(&w, "classifier", &mean)
                }
            })
            .collect();
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(super::quality::checked(graph.clone()), weights.clone())
                .execution_provider(crate::cpu_for_test(opt))
                .build()
                .unwrap();
            let outputs = session
                .run(&[("input_values", &input), ("attention_mask", &mask)])
                .unwrap();
            let [tensor] = outputs.as_slice() else {
                panic!("expected one SEW-D output")
            };
            let frames = geometry.frames(samples).unwrap();
            assert_eq!(
                tensor.shape,
                if base {
                    vec![2, frames, HIDDEN]
                } else if ctc {
                    vec![2, frames, LABELS]
                } else {
                    vec![2, 2]
                }
            );
            let values = tensor.to_vec_f32();
            assert_eq!(values.len(), expected.len());
            for (i, (&a, &b)) in values.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 5e-4,
                    "{class} {opt} {i}: Native={a} scalar={b}"
                );
            }
        }
    }
}

#[test]
fn sewd_rejects_even_convolution_or_missing_separate_relative_projection() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(true, 4, true);
    cfg["model_type"] = json!("sew-d");
    cfg["architectures"] = json!(["SEWDModel"]);
    cfg["share_att_key"] = json!(false);
    cfg["norm_rel_ebd"] = json!("none");
    cfg["position_buckets"] = json!(4);
    let mut w = sew_fixture(2, 4, false);
    w.remove("encoder.layer_norm.weight").unwrap();
    w.remove("encoder.layer_norm.bias").unwrap();
    w.insert(
        SEWD_TABLE.into(),
        SourceTensor {
            shape: vec![8, HIDDEN],
            values: vec![0.1; 8 * HIDDEN],
        },
    );
    for (kernel, expected) in [
        (2, "odd first-layer convolution"),
        (0, "pos_key_proj.weight"),
    ] {
        cfg["conv_kernel_size"] = json!(kernel);
        write_mapped_checkpoint(
            root.path(),
            &w,
            &cfg,
            |name| Some(sewd_key(name, false)),
            &[],
        );
        let Err(err) = import_sew_d_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            WaveformMask::Unmasked,
        ) else {
            panic!("must reject invalid convolution geometry or missing relative affine");
        };
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
}

fn xvector_fixture(cfg: &mut Value, family: &str, weighted: bool) -> Weights {
    let mut w = match family {
        "data2vec-audio" => stacked_fixture(cfg, 4, true),
        "wavlm" => relative_fixture(cfg, 1),
        _ => fixture(true, 4, true, false),
    };
    cfg["tdnn_dim"] = json!([3, 4]);
    cfg["tdnn_kernel"] = json!([2, 3]);
    cfg["tdnn_dilation"] = json!([2, 1]);
    cfg["xvector_output_dim"] = json!(5);
    cfg["num_labels"] = json!(2);
    cfg["use_weighted_layer_sum"] = json!(weighted);
    unispeech_training_metadata(cfg, family);
    let mut state = 0x8a6d_3871u32;
    let mut add = |name: String, shape: Vec<usize>| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as f32 * (0.9 / 255.) - 0.39
            })
            .collect();
        w.insert(name, SourceTensor { shape, values });
    };
    for (stem, output, input) in [
        ("projector", 3, HIDDEN),
        ("tdnn.0.kernel", 3, 6),
        ("tdnn.1.kernel", 4, 9),
        ("feature_extractor", 5, 8),
        ("classifier", 5, 5),
    ] {
        add(format!("{stem}.weight"), vec![output, input]);
        add(format!("{stem}.bias"), vec![output]);
    }
    add("objective.weight".into(), vec![5, 2]);
    if weighted {
        add("layer_weights".into(), vec![2]);
    }
    w
}

fn xvector_source_name(family: &str, name: &str) -> String {
    if matches!(
        name,
        "layer_weights"
            | "objective.weight"
            | "feature_extractor.weight"
            | "feature_extractor.bias"
    ) || ["projector.", "tdnn.", "classifier."]
        .iter()
        .any(|prefix| name.starts_with(prefix))
    {
        name.into()
    } else {
        format!("{}.{name}", family.replace('-', "_"))
    }
}

fn xvector_oracle(
    w: &Weights,
    hidden: &[Vec<f32>],
    visible: Option<usize>,
) -> (Vec<f32>, Vec<f32>) {
    let mut frames: Vec<_> = hidden.iter().map(|x| linear(w, "projector", x)).collect();
    for (i, kernel, dilation) in [(0, 2, 2), (1, 3, 1)] {
        let span = dilation * (kernel - 1);
        frames = (0..frames.len() - span)
            .map(|pos| {
                let taps: Vec<_> = (0..kernel)
                    .flat_map(|tap| frames[pos + tap * dilation].iter().copied())
                    .collect();
                linear(w, &format!("tdnn.{i}.kernel"), &taps)
                    .into_iter()
                    .map(|x| x.max(0.))
                    .collect()
            })
            .collect();
    }
    let count = visible.map_or(frames.len(), |n| (n - 3).min(frames.len()));
    let mut stats = [0.; 8];
    for channel in 0..4 {
        let read = || frames[..count].iter().map(|row| row[channel]);
        let mean = read().sum::<f32>() / count as f32;
        stats[channel] = mean;
        stats[4 + channel] =
            (read().map(|x| (x - mean).powi(2)).sum::<f32>() / (count - 1) as f32).sqrt();
    }
    let embedding = linear(w, "feature_extractor", &stats);
    (linear(w, "classifier", &embedding), embedding)
}

#[test]
fn waveform_xvector_uses_dilated_taps_and_source_sample_statistics() {
    let samples = 37;
    let valid_samples = [25, 37];
    let wave: Vec<_> = (0..2 * samples)
        .map(|i| (i as f32 * 0.41).sin() + 0.2 * (i as f32 * 0.13).cos())
        .collect();
    let keep: Vec<i64> = valid_samples
        .iter()
        .flat_map(|&n| (0..samples).map(move |i| i64::from(i < n)))
        .collect();
    let input = Tensor::from_f32(&[2, samples], &wave).unwrap();
    let mask = Tensor::from_i64(&[2, samples], &keep).unwrap();
    for (family, class, pre, weighted) in [
        ("unispeech-sat", "UniSpeechSatForXVector", true, true),
        ("wav2vec2", "Wav2Vec2ForXVector", false, false),
        ("data2vec-audio", "Data2VecAudioForXVector", false, true),
        ("wavlm", "WavLMForXVector", true, false),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut cfg = config(true, 4, true);
        cfg["model_type"] = json!(family);
        cfg["architectures"] = json!([class]);
        cfg["do_stable_layer_norm"] = json!(pre);
        let w = xvector_fixture(&mut cfg, family, weighted);
        write_mapped_checkpoint(
            root.path(),
            &w,
            &cfg,
            |name| Some(xvector_source_name(family, name)),
            &[],
        );
        for mode in [WaveformMask::Unmasked, WaveformMask::RightPadded] {
            let imported = import_waveform_xvector_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
                mode,
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
            assert_eq!(imported.embedding_size, 5);
            assert_eq!(
                (
                    imported.samples.total_samples,
                    imported.samples.valid_samples
                ),
                (25, 21)
            );
            assert_eq!(imported.graph.opset_import(""), Some(29));
            assert!(
                imported
                    .graph
                    .nodes()
                    .values()
                    .all(|node| node.is_default_domain())
            );
            assert!(
                imported
                    .weights
                    .named_initializer("objective.weight")
                    .is_none()
            );
            let file = fs::read(root.path().join("model.safetensors")).unwrap();
            let body = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
            let header: Value = serde_json::from_slice(&file[8..body]).unwrap();
            for name in [
                "tdnn.0.kernel.weight",
                "feature_extractor.weight",
                "classifier.weight",
            ] {
                let weight = imported.weights.named_initializer(name).unwrap();
                let (_, offset, len) = imported
                    .weights
                    .external_mmap_provenance(weight.weight())
                    .unwrap();
                let range = &header[name]["data_offsets"];
                let from = body + range[0].as_u64().unwrap() as usize;
                let to = body + range[1].as_u64().unwrap() as usize;
                assert_eq!((offset, len), (from, to - from));
                assert_eq!(
                    imported.weights.bytes(weight.weight()).unwrap(),
                    &file[from..to]
                );
            }
            let mut expected = [Vec::new(), Vec::new()];
            for (row, valid) in wave.chunks_exact(samples).zip(valid_samples) {
                let visible = (mode == WaveformMask::RightPadded)
                    .then(|| imported.geometry.frames(valid).unwrap());
                let features = stem(&w, row, true);
                let encoded = encoder(
                    &w,
                    &features,
                    visible.unwrap_or(features.len()),
                    4,
                    false,
                    pre,
                );
                let (logits, embedding) = xvector_oracle(&w, &encoded, visible);
                expected[0].extend(logits);
                expected[1].extend(embedding);
            }
            let mut feeds = vec![("input_values", &input)];
            if mode == WaveformMask::RightPadded {
                feeds.push(("attention_mask", &mask));
            }
            for opt in ["none", "all"] {
                let mut session = InferenceSession::builder()
                    .model_graph(
                        super::quality::checked(imported.graph.clone()),
                        imported.weights.clone(),
                    )
                    .execution_provider(crate::cpu_for_test(opt))
                    .build()
                    .unwrap();
                assert_eq!(
                    session
                        .outputs()
                        .iter()
                        .map(|p| p.name.as_str())
                        .collect::<Vec<_>>(),
                    ["logits", "embeddings"]
                );
                let actual = session.run(&feeds).unwrap();
                for (tensor, expected) in actual.iter().zip(&expected) {
                    assert_eq!(tensor.shape, [2, 5]);
                    let values = tensor.to_vec_f32();
                    assert_eq!(values.len(), expected.len());
                    for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
                        assert!(
                            (a - b).abs() < 5e-4,
                            "{class} {mode:?} {opt} {i}: Native={a} scalar={b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn waveform_xvector_rejects_mismatched_tdnn_geometry_and_training_role() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(true, 4, true);
    cfg["architectures"] = json!(["Wav2Vec2ForXVector"]);
    let mut w = xvector_fixture(&mut cfg, "wav2vec2", false);
    w.remove("objective.weight").unwrap();
    for (dilation, expected) in [
        (json!([2]), "TDNN widths"),
        (json!([2, 1]), "objective.weight"),
    ] {
        cfg["tdnn_dilation"] = dilation;
        write_mapped_checkpoint(
            root.path(),
            &w,
            &cfg,
            |name| Some(xvector_source_name("wav2vec2", name)),
            &[],
        );
        let Err(err) = import_waveform_xvector_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            WaveformMask::Unmasked,
        ) else {
            panic!("must reject incomplete XVector geometry or source weights");
        };
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
}

#[test]
fn wavlm_features_preserve_signed_buckets_and_per_layer_gates_on_a_shared_table() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(true, 4, true);
    cfg["model_type"] = json!("wavlm");
    cfg["architectures"] = json!(["WavLMModel"]);
    cfg["do_stable_layer_norm"] = json!(true);
    let w = relative_fixture(&mut cfg, 2);
    write(root.path(), &w, &cfg);
    let imported = import_wavlm_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        WaveformMask::RightPadded,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let file = fs::read(root.path().join("model.safetensors")).unwrap();
    let data = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&file[8..data]).unwrap();
    for (name, tensor) in w
        .iter()
        .filter(|(name, _)| name.contains("gru_rel_pos") || *name == RELATIVE_TABLE)
    {
        let bound = imported.weights.named_initializer(name).unwrap();
        let (_, offset, len) = imported
            .weights
            .external_mmap_provenance(bound.weight())
            .unwrap();
        assert_eq!(
            (offset, len),
            (
                data + header[name]["data_offsets"][0].as_u64().unwrap() as usize,
                tensor.values.len() * 4,
            )
        );
    }
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .values()
            .all(|n| n.is_default_domain())
    );
    let samples = 49;
    let valid_samples = [49, 37];
    let wave: Vec<_> = (0..2 * samples)
        .map(|i| (i as f32 * 0.21).cos() - (i as f32 * 0.071).sin() * 0.7)
        .collect();
    let expected: Vec<_> = wave
        .chunks_exact(samples)
        .zip(valid_samples)
        .flat_map(|(row, valid)| {
            let features = stem(&w, row, true);
            encoder(
                &w,
                &features,
                imported.geometry.frames(valid).unwrap(),
                4,
                false,
                true,
            )
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
        })
        .collect();
    let keep: Vec<i64> = valid_samples
        .iter()
        .flat_map(|&n| (0..samples).map(move |i| i64::from(i < n)))
        .collect();
    let input = Tensor::from_f32(&[2, samples], &wave).unwrap();
    let mask = Tensor::from_i64(&[2, samples], &keep).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(imported.graph), imported.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let out = session
        .run(&[("input_values", &input), ("attention_mask", &mask)])
        .unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(
        out[0].shape,
        [2, imported.geometry.frames(samples).unwrap(), HIDDEN]
    );
    let actual = out[0].to_vec_f32();
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.into_iter().zip(expected) {
        assert!((a - b).abs() < 5e-4, "Native={a} scalar={b}");
    }
    let over_limit = 5 + 4 * (5793 - 1);
    let input = Tensor::from_f32(&[1, over_limit], &vec![0.1; over_limit]).unwrap();
    let mask = Tensor::from_i64(&[1, over_limit], &vec![1; over_limit]).unwrap();
    let Err(err) = session.run(&[("input_values", &input), ("attention_mask", &mask)]) else {
        panic!("one waveform with 5793 frames exceeds the two-head score budget");
    };
    assert!(
        err.to_string()
            .contains("check_relative_score_element_limit"),
        "{err}"
    );
}

#[test]
fn wavlm_rejects_an_invalid_logarithmic_span() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(true, 4, true);
    cfg["model_type"] = json!("wavlm");
    cfg["architectures"] = json!(["WavLMModel"]);
    let w = relative_fixture(&mut cfg, 1);
    cfg["max_bucket_distance"] = json!(BUCKETS / 4);
    write(root.path(), &w, &cfg);
    let Err(err) = import_wavlm_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        WaveformMask::Unmasked,
    ) else {
        panic!("must reject a zero logarithmic denominator");
    };
    assert!(format!("{err:#}").contains("max_bucket_distance"));
}

#[test]
fn data2vec_audio_feature_graph_preserves_the_grouped_position_stack() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(true, 3, false);
    cfg["model_type"] = json!("data2vec-audio");
    cfg["architectures"] = json!(["Data2VecAudioModel"]);
    cfg.as_object_mut().unwrap().remove("feat_extract_norm");
    let w = stacked_fixture(&mut cfg, 3, false);
    write(root.path(), &w, &cfg);
    let imported = import_data2vec_audio_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        WaveformMask::Unmasked,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let bytes = fs::read(root.path().join("model.safetensors")).unwrap();
    let body = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..body]).unwrap();
    for (name, tensor) in w.iter().filter(|(name, _)| name.starts_with(STACK)) {
        let bound = imported.weights.named_initializer(name).unwrap();
        let (_, offset, len) = imported
            .weights
            .external_mmap_provenance(bound.weight())
            .unwrap();
        assert_eq!(
            (offset, len),
            (
                body + header[name]["data_offsets"][0].as_u64().unwrap() as usize,
                tensor.values.len() * 4
            ),
        );
    }
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(imported.graph), imported.weights)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    assert_eq!(
        session
            .outputs()
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        ["last_hidden_state", "extract_features"],
    );
    let wave: Vec<_> = (0..17).map(|i| (i as f32 * 0.21).cos()).collect();
    let features = stem(&w, &wave, true);
    let hidden = encoder(&w, &features, features.len(), 3, false, false);
    let tensor = Tensor::from_f32(&[1, wave.len()], &wave).unwrap();
    let actual = session.run(&[("input_values", &tensor)]).unwrap();
    for (tensor, rows) in actual.iter().zip([hidden, features]) {
        assert_eq!(tensor.shape[1], rows.len());
        let actual = tensor.to_vec_f32();
        let expected: Vec<_> = rows.into_iter().flatten().collect();
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 5e-4, "Native={a} scalar={b}");
        }
    }
    cfg["num_conv_pos_embeddings"] = json!(0);
    fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    let Err(err) = import_data2vec_audio_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        WaveformMask::Unmasked,
    ) else {
        panic!("must reject an empty position stack");
    };
    assert!(format!("{err:#}").contains("num_conv_pos_embeddings"));
}

#[test]
fn higgs_nested_hubert_retains_original_namespace_and_both_hidden_taps() {
    use onnx_transformers_importer::import_higgs_audio_v2_hubert_checkpoint;

    let root = tempfile::tempdir().unwrap();
    let w = fixture(false, 3, false, true);
    let mut semantic = config(false, 3, false);
    semantic["model_type"] = json!("hubert");
    let fields = semantic.as_object_mut().unwrap();
    fields.remove("architectures");
    fields.remove("dtype");
    let cfg = json!({
        "model_type": "higgs_audio_v2_tokenizer", "dtype": "float32",
        "codebook_dim": 1, "codebook_size": 2, "sample_rate": 24000, "target_bandwidths": [2.],
        "acoustic_model_config": {"model_type": "dac", "hidden_size": 1, "decoder_hidden_size": 2,
            "downsampling_ratios": [3], "upsampling_ratios": [3]},
        "semantic_model_config": semantic,
    });
    write_mapped_checkpoint(
        root.path(),
        &w,
        &cfg,
        |key| Some(format!("semantic_model.{key}")),
        &[("encoder_semantic.foreign", &[1], &[1.])],
    );
    let m = import_higgs_audio_v2_hubert_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(m.graph.opset_import(""), Some(29));
    assert!(
        m.weights
            .named_initializer("encoder_semantic.foreign")
            .is_none()
    );
    let weight = m
        .weights
        .named_initializer("semantic_model.feature_projection.projection.weight")
        .unwrap();
    assert!(
        m.weights
            .external_mmap_provenance(weight.weight())
            .is_some()
    );
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(m.graph), m.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let wave: Vec<_> = (0..17).map(|i| (0.38 * i as f32).cos()).collect();
    let features = stem(&w, &wave, false);
    let projected: Vec<_> = features
        .iter()
        .map(|f| linear(&w, "feature_projection.projection", f))
        .collect();
    let positions = weight_normalized_position(&w, &projected, 3, true);
    let first = projected.iter().zip(positions).flat_map(|(a, b)| {
        let rows: Vec<_> = a.iter().zip(b).map(|(a, b)| a + b).collect();
        norm(&w, "encoder.layer_norm", &rows, EPS)
    });
    let last = encoder(&w, &features, features.len(), 3, true, false)
        .into_iter()
        .flatten();
    let input = Tensor::from_f32(&[1, wave.len()], &wave).unwrap();
    let out = session.run(&[("input_values", &input)]).unwrap();
    assert_eq!(out[0].shape, [1, 2, features.len(), HIDDEN]);
    for (got, want) in out[0].to_vec_f32().iter().zip(first.chain(last)) {
        assert!((got - want).abs() < 5e-4, "{got} vs {want}");
    }
}

#[test]
fn hubert_base_exposes_only_original_hidden_frames() {
    let root = tempfile::tempdir().unwrap();
    let w = fixture(false, 3, false, true);
    let mut cfg = config(false, 3, false);
    cfg["model_type"] = json!("hubert");
    cfg["architectures"] = json!(["HubertModel"]);
    write(root.path(), &w, &cfg);
    let imported = import_hubert_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        WaveformMask::Unmasked,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(imported.graph), imported.weights)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    assert_eq!(session.outputs().len(), 1);
    assert_eq!(session.outputs()[0].name, "last_hidden_state");
    let wave: Vec<_> = (0..17).map(|i| (i as f32 * 0.38).cos()).collect();
    let features = stem(&w, &wave, false);
    let expected: Vec<_> = encoder(&w, &features, features.len(), 3, true, false)
        .into_iter()
        .flatten()
        .collect();
    let tensor = Tensor::from_f32(&[1, wave.len()], &wave).unwrap();
    let actual = session.run(&[("input_values", &tensor)]).unwrap();
    assert_eq!(actual[0].shape, [1, features.len(), HIDDEN]);
    for (a, b) in actual[0].to_vec_f32().iter().zip(expected) {
        assert!((a - b).abs() < 5e-4, "Native={a} scalar={b}");
    }
}

#[test]
fn waveform_ctc_rejects_out_of_range_blank_or_missing_head() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config(false, 4, false);
    cfg["architectures"] = json!(["Wav2Vec2ForCTC"]);
    cfg["vocab_size"] = json!(LABELS);
    cfg["pad_token_id"] = json!(LABELS);
    let w = fixture(false, 4, false, false);
    let error = || {
        let Err(err) = import_waveform_ctc_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            WaveformMask::Unmasked,
        ) else {
            panic!("must reject invalid CTC profile")
        };
        format!("{err:#}")
    };
    let write = |cfg: &Value| {
        write_mapped_checkpoint(
            root.path(),
            &w,
            cfg,
            |name| Some(format!("wav2vec2.{name}")),
            &[],
        )
    };
    write(&cfg);
    assert!(error().contains("CTC blank"));
    cfg["pad_token_id"] = json!(0);
    write(&cfg);
    assert!(error().contains("lm_head.weight"));
}

#[test]
fn wav2vec2_rejects_non_base_configs_and_ambiguous_weight_norm() {
    let root = tempfile::tempdir().unwrap();
    let w = fixture(false, 4, false, false);
    let error = || {
        import_wav2vec2_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            WaveformMask::Unmasked,
        )
        .err()
        .expect("invalid checkpoint must fail")
    };
    for (field, value) in [
        ("architectures", json!(["Wav2Vec2ForCTC"])),
        ("conv_pos_batch_norm", json!(true)),
        ("adapter_attn_dim", json!(2)),
        ("conv_stride", json!([2, 0])),
        ("dtype", json!("float16")),
        ("quantization_config", json!({})),
    ] {
        let mut cfg = config(false, 4, false);
        cfg[field] = value;
        write(root.path(), &w, &cfg);
        let error = error();
        assert!(format!("{error:#}").contains(field), "{field}: {error:#}");
    }
    let (g, _) = position_names(true);
    write_mapped_checkpoint(
        root.path(),
        &w,
        &config(false, 4, false),
        |name| Some(name.into()),
        &[(&g, &[1, 1, 4], &[1.; 4])],
    );
    assert!(format!("{:#}", error()).contains("weight-normalized pair"));
}
