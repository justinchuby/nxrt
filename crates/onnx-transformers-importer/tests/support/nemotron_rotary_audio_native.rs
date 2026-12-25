use super::{
    Admission, SourceTensor, Weights, add, gelu_exact, linear, norm, write_mapped_checkpoint,
};
use half::bf16;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, NemotronAudioComponent as Kind, NemotronRotaryAudioPorts,
    import_nemotron_rotary_audio_checkpoint, import_nemotron_speaker_fusion_checkpoint,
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

#[test]
fn nemotron_speaker_fusion_binds_release_ranges_and_rejects_unaligned_frames() {
    const PREFIX: &str = "perception.encoder.";
    const SPEAKERS: usize = 3;
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type": "nemo_speechlm",
        "architectures": ["Nemotron3_5TranscribeForConditionalGeneration"],
        "dtype": "bfloat16",
        "audio_config": {
            "model_type": "nemotron3_5_transcribe_audio",
            "asr_config": {"hidden_size": H, "subsampling_factor": FACTOR},
            "diarization_config": {
                "audio_config": {"subsampling_factor": FACTOR},
                "head_config": {"num_speakers": SPEAKERS, "subsampling_factor": FACTOR}
            },
        },
        "spk_kernel_scale": 1
    });
    let parameter = |values: &[f32]| SourceTensor {
        shape: vec![values.len()],
        values: values.to_vec(),
    };
    let weights = Weights::from([
        ("asr_norm.weight".into(), parameter(&[1., 0.75, 1.25, 1.5])),
        ("asr_norm.bias".into(), parameter(&[0.25, -0.5, 0., 0.125])),
        ("diar_norm.weight".into(), parameter(&[1., 0.75, 1.25])),
        ("diar_norm.bias".into(), parameter(&[0., 0.25, -0.125])),
    ]);
    let encode = |values: &[f32]| -> Vec<_> {
        values
            .iter()
            .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
            .collect()
    };
    let mut data = Vec::new();
    let mut header = serde_json::Map::new();
    for (role, param) in &weights {
        let start = data.len();
        data.extend(encode(&param.values));
        header.insert(
            format!("{PREFIX}{role}"),
            json!({
                "dtype": "BF16", "shape": param.shape, "data_offsets": [start, data.len()]
            }),
        );
    }
    let unused = "perception.proj.bias";
    header.insert(
        unused.into(),
        json!({
            "dtype": "BF16", "shape": [1], "data_offsets": [data.len(), data.len() + 2]
        }),
    );
    data.extend(encode(&[0.]));
    let mut header_bytes = serde_json::to_vec(&header).unwrap();
    header_bytes.resize(header_bytes.len().next_multiple_of(8), b' ');
    let header_end = 8 + header_bytes.len();
    let file = [
        (header_bytes.len() as u64).to_le_bytes().to_vec(),
        header_bytes,
        data,
    ]
    .concat();
    fs::write(root.path().join("model.safetensors"), &file).unwrap();
    let config_path = root.path().join("config.json");
    fs::write(&config_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let import = || {
        import_nemotron_speaker_fusion_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let imported = import().unwrap();
    assert_eq!(imported.dtype, nxrt_ir::DataType::BFloat16);
    assert_eq!(imported.frames_per_feature, FACTOR);
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain())
    );
    assert!(imported.weights.named_initializer(unused).is_none());
    for role in weights.keys() {
        let key = format!("{PREFIX}{role}");
        let bound = imported.weights.named_initializer(&key).unwrap();
        let (_, start, len) = imported
            .weights
            .external_mmap_provenance(bound.weight())
            .unwrap();
        assert_eq!(
            start,
            header_end + header[&key]["data_offsets"][0].as_u64().unwrap() as usize
        );
        assert_eq!(len, weights[role].values.len() * 2);
        assert_eq!(bound.weight().dtype(), nxrt_ir::DataType::BFloat16);
        assert_eq!(
            imported.weights.bytes(bound.weight()).unwrap(),
            &file[start..start + len]
        );
    }

    let states = [1., 0.5, -1., 2., 0., -1., 1., 4.];
    let all_logits = [8., 0., 8., 2., 0., -6., -2., -6., 0., -4., 8., 2.];
    let make_tensor = |shape, values| {
        Tensor::from_raw(nxrt_ir::DataType::BFloat16, shape, &encode(values)).unwrap()
    };
    let state_input = make_tensor(vec![1, 2, H], &states);
    let logits_input = make_tensor(vec![1, 2 * FACTOR, SPEAKERS], &all_logits);
    let mut session = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let out = session
        .run(&[
            ("asr_states", &state_input),
            ("diarization_logits", &logits_input),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [1, 2, H]);
    assert_eq!(out[1].as_bytes(), state_input.as_bytes());
    assert_eq!(out[2].as_bytes(), logits_input.as_bytes());
    let round = |x| bf16::from_f32(x).to_f32();
    let expected = states
        .chunks_exact(H)
        .zip(all_logits.chunks_exact(FACTOR * SPEAKERS))
        .flat_map(|(state, logits)| {
            let active: Vec<_> = (0..SPEAKERS)
                .map(|i| {
                    let mean = logits
                        .iter()
                        .skip(i)
                        .step_by(SPEAKERS)
                        .map(|&x| round(1. / (1. + (-x).exp())))
                        .sum::<f32>()
                        / FACTOR as f32;
                    if round(mean) > 0.5 { 1. } else { 0. }
                })
                .collect();
            let speaker = norm(&weights, "diar_norm", &active, EPS);
            norm(&weights, "asr_norm", state, EPS)
                .into_iter()
                .enumerate()
                .map(move |(dim, asr)| {
                    let value: f32 = speaker
                        .iter()
                        .enumerate()
                        .map(|(slot, &x)| {
                            let phase =
                                slot as f32 / 10000_f32.powf((dim / 2 * 2) as f32 / H as f32);
                            round(x)
                                * round(if dim.is_multiple_of(2) {
                                    phase.sin()
                                } else {
                                    phase.cos()
                                })
                        })
                        .sum();
                    round(round(asr) + round(value))
                })
        });
    for (i, (bytes, want)) in out[0].as_bytes().chunks_exact(2).zip(expected).enumerate() {
        let got = bf16::from_le_bytes(bytes.try_into().unwrap()).to_f32();
        assert!((got - want).abs() <= 0.02, "element {i}: {got} vs {want}");
    }
    let too_short = make_tensor(vec![1, FACTOR, SPEAKERS], &all_logits[..FACTOR * SPEAKERS]);
    assert!(
        session
            .run(&[
                ("asr_states", &state_input),
                ("diarization_logits", &too_short)
            ])
            .is_err()
    );

    cfg["audio_config"]["diarization_config"]["head_config"]["subsampling_factor"] =
        json!(FACTOR + 1);
    fs::write(&config_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let error = import()
        .err()
        .expect("conflicting frame ratios must be rejected");
    assert!(format!("{error:#}").contains("frame ratios differ"));
}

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
