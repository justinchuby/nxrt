use super::{Admission, SourceTensor, Weights, gelu_exact, linear, norm, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, WaveformMask, import_wav2vec2_checkpoint};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const HIDDEN: usize = 4;
const INTERMEDIATE: usize = 7;
const HEADS: usize = 2;
const GROUPS: usize = 2;
const STEM: [(usize, usize, usize); 2] = [(3, 3, 2), (3, 2, 2)];
const FEATURES: usize = 3;
// Deliberately differs from the stem normalization epsilon.
const EPS: f32 = 0.003;
const POSITION: &str = "encoder.pos_conv_embed.conv";
const LAYER: &str = "encoder.layers.0";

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
    x.iter()
        .map(|f| norm(w, "feature_projection.layer_norm", f, EPS))
        .collect()
}

fn encoder(
    w: &Weights,
    features: &[Vec<f32>],
    valid: usize,
    kernel: usize,
    legacy: bool,
) -> Vec<Vec<f32>> {
    let mut x: Vec<_> = features
        .iter()
        .map(|f| linear(w, "feature_projection.projection", f))
        .collect();
    for frame in &mut x[valid..] {
        frame.fill(0.);
    }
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
        &x,
        &effective,
        Some(&w[&format!("{POSITION}.bias")]),
        GROUPS,
        1,
        kernel / 2,
    );
    if kernel.is_multiple_of(2) {
        position.pop();
    }
    for (frame, pos) in x.iter_mut().zip(position) {
        for (f, p) in frame.iter_mut().zip(pos) {
            *f += gelu_exact(p);
        }
        *frame = norm(w, "encoder.layer_norm", frame, EPS);
    }
    let project = |role: &str| -> Vec<Vec<f32>> {
        x.iter()
            .map(|f| linear(w, &format!("{LAYER}.attention.{role}_proj"), f))
            .collect()
    };
    let (q, k, v) = (project("q"), project("k"), project("v"));
    let head_width = HIDDEN / HEADS;
    x.iter()
        .zip(q)
        .map(|(frame, query)| {
            let mut attended = [0.; HIDDEN];
            for h in 0..HEADS {
                let d = h * head_width;
                let scores: Vec<_> = k[..valid]
                    .iter()
                    .map(|key| {
                        (d..d + head_width).map(|j| query[j] * key[j]).sum::<f32>()
                            / (head_width as f32).sqrt()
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
            let attended = linear(w, &format!("{LAYER}.attention.out_proj"), &attended);
            let residual = super::add(frame, &attended);
            let input = norm(w, &format!("{LAYER}.layer_norm"), &residual, EPS);
            let intermediate: Vec<_> = linear(
                w,
                &format!("{LAYER}.feed_forward.intermediate_dense"),
                &input,
            )
            .into_iter()
            .map(gelu_exact)
            .collect();
            let output = linear(
                w,
                &format!("{LAYER}.feed_forward.output_dense"),
                &intermediate,
            );
            norm(
                w,
                &format!("{LAYER}.final_layer_norm"),
                &super::add(&input, &output),
                EPS,
            )
        })
        .collect()
}

fn write(root: &Path, weights: &Weights, cfg: &Value) {
    write_mapped_checkpoint(root, weights, cfg, |name| Some(name.into()), &[]);
}

#[test]
fn wav2vec2_waveform_features_and_mask_match_scalar_oracle() {
    for (layer_norm, kernel, bias, legacy) in [(false, 4, false, false), (true, 3, true, true)] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(layer_norm, kernel, bias, legacy);
        write(root.path(), &w, &config(layer_norm, kernel, bias));
        let bytes = fs::read(root.path().join("model.safetensors")).unwrap();
        let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[8..data]).unwrap();
        for mode in [WaveformMask::RightPadded, WaveformMask::Unmasked] {
            let imported = import_wav2vec2_checkpoint(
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
                .model_graph(imported.graph, imported.weights)
                .device(DevicePreference::Cpu)
                .option("optimization", "none")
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
                    expected_hidden
                        .extend(encoder(&w, &f, valid, kernel, legacy).into_iter().flatten());
                    expected_features.extend(f.into_iter().flatten());
                }
                for (name, actual, expected) in [
                    ("last_hidden_state", hidden, expected_hidden),
                    ("extract_features", features, expected_features),
                ] {
                    for (i, (a, b)) in actual.to_vec_f32().into_iter().zip(expected).enumerate() {
                        assert!(
                            (a - b).abs() < 5e-4,
                            "{name}[{i}] ({mode:?}, kernel {kernel}): Native={a} scalar={b}"
                        );
                    }
                }
            }
        }
    }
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
        ("do_stable_layer_norm", json!(true)),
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
