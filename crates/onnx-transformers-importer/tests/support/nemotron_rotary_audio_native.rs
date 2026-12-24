use super::{
    Admission, SourceTensor, Weights, add, gelu_exact, linear, norm, write_mapped_checkpoint,
};
use half::bf16;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, NemotronAudioComponent as Kind, NemotronRotaryAudioPorts,
    import_nemotron_rotary_audio_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const H: usize = 4;
const INNER: usize = 7;
const BINS: usize = 2;
const FACTOR: usize = 2;
const EPS: f32 = 1e-5;
const THETA: f32 = 49.;
const RESIDUAL: f32 = 0.3;
const ATTENTION: &str = "layers.0.self_attn";
const LEGACY: &str = "perception.encoder.asr_encoder.";

fn fixture(kind: Kind, narrow: bool) -> Weights {
    let mut weights = Weights::new();
    let mut seed = 0xafea_9186_u32;
    let mut put = |name: String, shape: &[usize], unit| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = (seed >> 24) as f32 * (0.92 / 255.) - 0.46 + if unit { 1. } else { 0. };
                if narrow {
                    bf16::from_f32(v).to_f32()
                } else {
                    v
                }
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
    for role in [
        "input_layer_norm",
        "layer_norm",
        "layers.0.layer_norm1",
        "layers.0.layer_norm2",
    ] {
        put(format!("{role}.weight"), &[H], true);
        put(format!("{role}.bias"), &[H], false);
    }
    if kind != Kind::Diarization {
        for role in ["q_norm", "k_norm"] {
            put(format!("{ATTENTION}.{role}.weight"), &[H], true);
            put(format!("{ATTENTION}.{role}.bias"), &[H], false);
        }
    }
    if kind == Kind::Timestamp {
        put("upsampler.weight".into(), &[H, H, FACTOR], false);
        put("upsampler.bias".into(), &[H], false);
    } else {
        put(
            "embedder.projection.weight".into(),
            &[H, BINS * FACTOR],
            false,
        );
    }
    for role in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        put(format!("{ATTENTION}.{role}.weight"), &[H, H], false);
    }
    put(format!("{ATTENTION}.o_proj.bias"), &[H], false);
    for (role, out, width) in [
        ("layers.0.mlp.fc1", INNER, H),
        ("layers.0.mlp.fc2", H, INNER),
    ] {
        put(format!("{role}.weight"), &[out, width], false);
        put(format!("{role}.bias"), &[out], false);
    }
    weights
}

fn publish_fixture(path: &Path, config: &Value, weights: &Weights, kind: Kind) {
    if kind != Kind::Asr {
        write_mapped_checkpoint(path, weights, config, |n| Some(n.into()), &[]);
        return;
    }
    let parent = json!({
        "model_type":"nemo_speechlm", "architectures":["Nemotron3_5TranscribeForConditionalGeneration"],
        "dtype":"bfloat16", "audio_config":{"asr_config":config},
    });
    fs::write(
        path.join("config.json"),
        serde_json::to_vec(&parent).unwrap(),
    )
    .unwrap();
    let mut header = serde_json::Map::new();
    let mut bytes = Vec::new();
    let mut put = |role: &str, dims: &[usize], values: &[f32]| {
        let start = bytes.len();
        bytes.extend(values.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()));
        header.insert(
            role.to_owned(),
            json!({"dtype":"BF16","shape":dims,"data_offsets":[start,bytes.len()]}),
        );
    };
    let qkv = ["q_proj", "k_proj", "v_proj"]
        .map(|role| {
            weights[&format!("{ATTENTION}.{role}.weight")]
                .values
                .as_slice()
        })
        .concat();
    put(
        &format!("{LEGACY}layers.0.attn.w_qkv.weight"),
        &[3 * H, H],
        &qkv,
    );
    put("perception.proj.bias", &[H], &[0.; H]);
    for (key, tensor) in weights {
        if ["q_proj", "k_proj", "v_proj"]
            .iter()
            .any(|q| key == &format!("{ATTENTION}.{q}.weight"))
        {
            continue;
        }
        let converted = key
            .replace("embedder.projection", "pre_encode.proj")
            .replace("input_layer_norm.", "embed_norm.")
            .replace("layer_norm.", "final_norm.")
            .replace("layer_norm1.", "norm1.")
            .replace("layer_norm2.", "norm2.")
            .replace("self_attn.o_proj.", "attn.out_proj.")
            .replace("self_attn.", "attn.")
            .replace("mlp.fc1.", "ffn.net.0.")
            .replace("mlp.fc2.", "ffn.net.3.");
        put(
            &format!("{LEGACY}{converted}"),
            &tensor.shape,
            &tensor.values,
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(&header);
    file.extend(&bytes);
    fs::write(path.join("model.safetensors"), file).unwrap();
}

fn project(w: &Weights, role: &str, x: &[f32]) -> Vec<f32> {
    if w.contains_key(&format!("{role}.bias")) {
        linear(w, role, x)
    } else {
        w[&format!("{role}.weight")]
            .values
            .chunks_exact(x.len())
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }
}

fn reference(w: &Weights, kind: Kind, input: &[f32], keep: &[i64], positions: &[i64]) -> Vec<f32> {
    let (rows, keep) = match kind {
        Kind::Asr => {
            let rows = input
                .chunks(BINS * FACTOR)
                .map(|part| {
                    let mut padded = [0.; BINS * FACTOR];
                    padded[..part.len()].copy_from_slice(part);
                    project(w, "embedder.projection", &padded)
                })
                .collect::<Vec<_>>();
            (rows, keep.iter().step_by(FACTOR).copied().collect())
        }
        Kind::Diarization => (
            input.chunks_exact(H).map(<[f32]>::to_vec).collect(),
            keep.to_vec(),
        ),
        Kind::Timestamp => {
            let mut rows = Vec::new();
            let weight = &w["upsampler.weight"].values;
            let bias = &w["upsampler.bias"].values;
            for x in input.chunks_exact(H) {
                for j in 0..FACTOR {
                    rows.push(
                        (0..H)
                            .map(|out| {
                                bias[out]
                                    + (0..H)
                                        .map(|i| x[i] * weight[(i * H + out) * FACTOR + j])
                                        .sum::<f32>()
                            })
                            .collect(),
                    );
                }
            }
            (rows, keep.iter().flat_map(|&m| [m; FACTOR]).collect())
        }
    };
    let x: Vec<_> = rows
        .iter()
        .map(|x| norm(w, "input_layer_norm", x, EPS))
        .collect();
    let projected = |role, qk: Option<&str>| {
        x.iter()
            .enumerate()
            .map(|(i, row)| {
                let n = norm(w, "layers.0.layer_norm1", row, EPS);
                let mut y = project(w, &format!("{ATTENTION}.{role}"), &n);
                if let Some(qk) = qk {
                    if kind != Kind::Diarization {
                        y = norm(w, &format!("{ATTENTION}.{qk}"), &y, EPS);
                    }
                    let width = if kind == Kind::Diarization { H } else { H / 2 };
                    let pos = positions.get(i).map_or(i as f32, |&p| p as f32);
                    let (left, right) = y[..width].split_at_mut(width / 2);
                    for (j, (a, b)) in left.iter_mut().zip(right).enumerate() {
                        let (s, c) = (pos * THETA.powf(-2. * j as f32 / width as f32)).sin_cos();
                        (*a, *b) = (*a * c - *b * s, *b * c + *a * s);
                    }
                }
                y
            })
            .collect::<Vec<_>>()
    };
    let (q, k, v) = (
        projected("q_proj", Some("q_norm")),
        projected("k_proj", Some("k_norm")),
        projected("v_proj", None),
    );
    x.iter()
        .zip(q)
        .enumerate()
        .flat_map(|(i, (x, q))| {
            let scores: Vec<_> = k
                .iter()
                .zip(&keep)
                .map(|(k, keep)| {
                    if *keep == 0 {
                        0.
                    } else {
                        (q.iter().zip(k).map(|(q, k)| q * k).sum::<f32>() / (H as f32).sqrt()).exp()
                    }
                })
                .collect();
            let total: f32 = scores.iter().sum();
            let attended: Vec<_> = (0..H)
                .map(|c| {
                    scores
                        .iter()
                        .zip(&v)
                        .map(|(s, rows)| s / total * rows[c])
                        .sum()
                })
                .collect();
            let x = add(x, &project(w, &format!("{ATTENTION}.o_proj"), &attended));
            let n = norm(w, "layers.0.layer_norm2", &x, EPS);
            let a: Vec<_> = project(w, "layers.0.mlp.fc1", &n)
                .into_iter()
                .map(gelu_exact)
                .collect();
            let mut output = norm(
                w,
                "layer_norm",
                &add(&x, &project(w, "layers.0.mlp.fc2", &a)),
                EPS,
            );
            if kind == Kind::Timestamp {
                for (x, &stem) in output.iter_mut().zip(&rows[i]) {
                    *x = stem + RESIDUAL * *x;
                }
            }
            output
        })
        .collect()
}

#[test]
fn nemotron_rotary_audio_matches_stacked_frames_embeddings_and_upsampling() {
    let mask = [1i64, 0, 0, 1, 1, 0, 1, 1, 0, 1];
    let positions = [0i64, 5, 2, 1, 6, 3];
    for (kind, model_type, dim, rows) in [
        (Kind::Asr, "nemotron3_5_transcribe_asr_audio", BINS, 3),
        (Kind::Diarization, "nemotron3_diarization_audio", H, 5),
        (
            Kind::Timestamp,
            "nemotron3_5_transcribe_word_timestamp",
            H,
            10,
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let weights = fixture(kind, kind == Kind::Asr);
        let config = json!({
            "model_type":model_type, "dtype":if kind == Kind::Asr { json!(null) } else { json!("float32") },
            "hidden_size":H, "intermediate_size":INNER, "num_hidden_layers":1,
            "num_attention_heads":1, "num_mel_bins":BINS, "subsampling_factor":FACTOR,
            "upsampling_factor":FACTOR, "residual_scale":RESIDUAL, "rope_theta":THETA,
        });
        publish_fixture(root.path(), &config, &weights, kind);
        let imported = import_nemotron_rotary_audio_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            NemotronRotaryAudioPorts {
                component: Some(kind),
                attention_mask: true,
                position_ids: kind == Kind::Asr,
                inputs_embeds: kind == Kind::Diarization,
            },
        )
        .unwrap_or_else(|e| panic!("{kind:?}: {e:#}"));
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        if kind == Kind::Asr {
            let bound = imported
                .weights
                .named_initializer(&format!("{LEGACY}layers.0.attn.w_qkv.weight"))
                .unwrap();
            let (_, _, size) = imported
                .weights
                .external_mmap_provenance(bound.weight())
                .unwrap();
            assert_eq!(size, 3 * H * H * 2);
            assert!(
                imported
                    .weights
                    .named_initializer("perception.proj.bias")
                    .is_none()
            );
        } else if kind == Kind::Diarization {
            assert!(
                imported
                    .weights
                    .named_initializer("embedder.projection.weight")
                    .is_none()
            );
        }
        let values: Vec<_> = (0..2 * 5 * dim).map(|i| (i as f32 * 0.439).sin()).collect();
        let expected: Vec<_> = values
            .chunks_exact(5 * dim)
            .zip(mask.chunks_exact(5))
            .enumerate()
            .flat_map(|(b, (x, m))| {
                reference(
                    &weights,
                    kind,
                    x,
                    m,
                    if kind == Kind::Asr {
                        &positions[b * 3..][..3]
                    } else {
                        &[]
                    },
                )
            })
            .collect();
        let x = Tensor::from_f32(&[2, 5, dim], &values).unwrap();
        let keep = Tensor::from_i64(&[2, 5], &mask).unwrap();
        let pos = Tensor::from_i64(&[2, 3], &positions).unwrap();
        let name = if kind == Kind::Asr {
            "input_features"
        } else {
            "inputs_embeds"
        };
        let mut inputs = vec![(name, &x), ("attention_mask", &keep)];
        if kind == Kind::Asr {
            inputs.push(("position_ids", &pos));
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let output = session
                .run(&inputs)
                .unwrap_or_else(|e| panic!("{kind:?} {optimization}: {e:#}"));
            assert_eq!(output[0].shape, [2, rows, H]);
            for (i, (a, &b)) in output[0]
                .to_vec_f32()
                .into_iter()
                .zip(&expected)
                .enumerate()
            {
                assert!(
                    (a - b).abs() < 7e-5,
                    "{kind:?} {optimization} {i}: {a} != {b}"
                );
            }
        }
    }
}
