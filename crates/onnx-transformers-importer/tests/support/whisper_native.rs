use super::{Admission, SourceTensor, Weights, gelu_exact, norm, write_mapped_checkpoint};
use half::{bf16, f16};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_audioflamingo3_encoder_checkpoint,
    import_audioflamingo3_projector_checkpoint, import_moss_transcribe_diarize_audio_checkpoint,
    import_moss_transcribe_diarize_projector_checkpoint, import_whisper_checkpoint,
    import_whisper_encoder_checkpoint,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, num::NonZeroUsize, path::Path, sync::Arc};

const PREFIX: &str = "model.encoder.";
const MEL: usize = 3;
const POSITIONS: usize = 4;
const FRAMES: usize = 2 * POSITIONS;
const HIDDEN: usize = 6;
const HEADS: usize = 2;
const FF: usize = 5;
const LAYERS: usize = 2;
const EPS: f32 = 1e-5;
const TARGET: usize = 6;
const VOCAB: usize = 8;
const DECODER_HEADS: usize = 3;
const EMBEDDING: &str = "model.decoder.embed_tokens.weight";
const OUT: &str = "proj_out.weight";

fn config() -> Value {
    json!({
        "model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"],
        "d_model": HIDDEN, "num_mel_bins": MEL, "max_source_positions": POSITIONS,
        "encoder_attention_heads": HEADS, "encoder_ffn_dim": FF, "encoder_layers": LAYERS,
        "activation_function": "gelu", "torch_dtype": "float32",
        "num_hidden_layers": LAYERS, "dropout": 0.1, "encoder_layerdrop": 0.2,
        "scale_embedding": true, "apply_spec_augment": true,
    })
}

fn fixture() -> Weights {
    let mut weights = Weights::new();
    let mut seed = 0x7123_dcc4u32;
    let mut add = |name: &str, dims: &[usize], center: f32| {
        let values = (0..dims.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                center + (seed >> 24) as f32 * (0.8 / 255.) - 0.4
            })
            .collect();
        weights.insert(
            name.into(),
            SourceTensor {
                shape: dims.to_vec(),
                values,
            },
        );
    };
    for (name, input) in [("conv1", MEL), ("conv2", HIDDEN)] {
        add(&format!("{name}.weight"), &[HIDDEN, input, 3], 0.);
        add(&format!("{name}.bias"), &[HIDDEN], 0.);
    }
    add("embed_positions.weight", &[POSITIONS, HIDDEN], 0.);
    add("layer_norm.weight", &[HIDDEN], 1.);
    add("layer_norm.bias", &[HIDDEN], 0.);
    for i in 0..LAYERS {
        for name in ["self_attn_layer_norm", "final_layer_norm"] {
            add(&format!("layers.{i}.{name}.weight"), &[HIDDEN], 1.);
            add(&format!("layers.{i}.{name}.bias"), &[HIDDEN], 0.);
        }
        for (role, out, input, bias) in [
            ("self_attn.q_proj", HIDDEN, HIDDEN, true),
            ("self_attn.k_proj", HIDDEN, HIDDEN, false),
            ("self_attn.v_proj", HIDDEN, HIDDEN, true),
            ("self_attn.out_proj", HIDDEN, HIDDEN, true),
            ("fc1", FF, HIDDEN, true),
            ("fc2", HIDDEN, FF, true),
        ] {
            add(&format!("layers.{i}.{role}.weight"), &[out, input], 0.);
            if bias {
                add(&format!("layers.{i}.{role}.bias"), &[out], 0.);
            }
        }
    }
    weights
}

fn conv(weights: &Weights, role: &str, x: &[f32], frames: usize, stride: usize) -> Vec<f32> {
    let channels = x.len() / frames;
    let filters = &weights[&format!("{role}.weight")].values;
    let bias = &weights[&format!("{role}.bias")].values;
    let mut out = Vec::new();
    for (filter, bias) in filters.chunks_exact(3 * channels).zip(bias) {
        for frame in (0..frames).step_by(stride) {
            let mut raw = *bias;
            for c in 0..channels {
                for tap in 0..3 {
                    if let Some(t) = (frame + tap).checked_sub(1).filter(|&t| t < frames) {
                        raw += filter[3 * c + tap] * x[c * frames + t];
                    }
                }
            }
            out.push(gelu_exact(raw));
        }
    }
    out
}

fn project(weights: &Weights, role: &str, x: &[f32]) -> Vec<f32> {
    let bias = weights.get(&format!("{role}.bias"));
    weights[&format!("{role}.weight")]
        .values
        .chunks_exact(x.len())
        .enumerate()
        .map(|(i, row)| {
            row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + bias.map_or(0., |b| b.values[i])
        })
        .collect()
}

fn attention_reference(
    weights: &Weights,
    stem: &str,
    heads: usize,
    query: &[Vec<f32>],
    memory: &[Vec<f32>],
    causal: Option<&[i64]>,
) -> Vec<Vec<f32>> {
    let projections = |rows: &[Vec<f32>], role: &str| {
        let path = format!("{stem}.{role}");
        rows.iter()
            .map(|x| project(weights, &path, x))
            .collect::<Vec<_>>()
    };
    let query = projections(query, "q_proj");
    let keys = projections(memory, "k_proj");
    let values = projections(memory, "v_proj");
    let width = HIDDEN / heads;
    let scale = (width as f64).sqrt().recip() as f32;
    query
        .iter()
        .enumerate()
        .map(|(i, q)| {
            let mut context = [0.; HIDDEN];
            for head in 0..heads {
                let start = head * width;
                let scores: Vec<_> = keys
                    .iter()
                    .enumerate()
                    .map(|(j, key)| {
                        if causal.is_some_and(|mask| j > i || mask[j] == 0) {
                            f32::MIN
                        } else {
                            (start..start + width)
                                .map(|d| (q[d] * scale) * key[d])
                                .sum()
                        }
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::MIN, f32::max);
                let probabilities: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = probabilities.iter().sum();
                for (lane, result) in context.iter_mut().enumerate().skip(start).take(width) {
                    *result = values
                        .iter()
                        .zip(&probabilities)
                        .map(|(v, p)| v[lane] * (p / sum))
                        .sum();
                }
            }
            project(weights, &format!("{stem}.out_proj"), &context)
        })
        .collect()
}

fn decoder_config(tied: bool) -> Value {
    let mut cfg = config();
    cfg["max_target_positions"] = json!(TARGET);
    cfg["vocab_size"] = json!(VOCAB);
    cfg["decoder_attention_heads"] = json!(DECODER_HEADS);
    cfg["decoder_layers"] = json!(LAYERS);
    cfg["decoder_ffn_dim"] = json!(FF);
    cfg["decoder_start_token_id"] = json!(2);
    cfg["tie_word_embeddings"] = json!(tied);
    cfg
}

fn decoder_fixture(tied: bool) -> Weights {
    let mut weights = fixture();
    let mut seed = 0x7f42_8173u32;
    let mut add = |name: String, shape: &[usize], center: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                center + (seed >> 24) as f32 * (0.75 / 255.) - 0.375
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
    add(EMBEDDING.into(), &[VOCAB, HIDDEN], 0.);
    if !tied {
        add(OUT.into(), &[VOCAB, HIDDEN], 0.);
    }
    let root = "model.decoder";
    add(
        format!("{root}.embed_positions.weight"),
        &[TARGET, HIDDEN],
        0.,
    );
    add(format!("{root}.layer_norm.weight"), &[HIDDEN], 1.);
    add(format!("{root}.layer_norm.bias"), &[HIDDEN], 0.);
    for i in 0..LAYERS {
        let stem = format!("{root}.layers.{i}");
        for name in [
            "self_attn_layer_norm",
            "encoder_attn_layer_norm",
            "final_layer_norm",
        ] {
            add(format!("{stem}.{name}.weight"), &[HIDDEN], 1.);
            add(format!("{stem}.{name}.bias"), &[HIDDEN], 0.);
        }
        for attn in ["self_attn", "encoder_attn"] {
            for role in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                add(
                    format!("{stem}.{attn}.{role}.weight"),
                    &[HIDDEN, HIDDEN],
                    0.,
                );
                if role != "k_proj" {
                    add(format!("{stem}.{attn}.{role}.bias"), &[HIDDEN], 0.);
                }
            }
        }
        for (role, n, k) in [("fc1", FF, HIDDEN), ("fc2", HIDDEN, FF)] {
            add(format!("{stem}.{role}.weight"), &[n, k], 0.);
            add(format!("{stem}.{role}.bias"), &[n], 0.);
        }
    }
    weights
}

fn decoder_reference(
    weights: &Weights,
    audio: &[f32],
    ids: &[i64],
    mask: &[i64],
    tied: bool,
) -> Vec<f32> {
    let memory: Vec<_> = audio.chunks_exact(HIDDEN).map(<[f32]>::to_vec).collect();
    let token_table = &weights[EMBEDDING].values;
    let position_table = &weights["model.decoder.embed_positions.weight"].values;
    let mut rows: Vec<Vec<f32>> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            (0..HIDDEN)
                .map(|d| token_table[id as usize * HIDDEN + d] + position_table[i * HIDDEN + d])
                .collect()
        })
        .collect();
    for layer in 0..LAYERS {
        let stem = format!("model.decoder.layers.{layer}");
        for (role, keep) in [("self_attn", Some(mask)), ("encoder_attn", None)] {
            let normalized: Vec<_> = rows
                .iter()
                .map(|row| norm(weights, &format!("{stem}.{role}_layer_norm"), row, EPS))
                .collect();
            let inputs = if keep.is_some() { &normalized } else { &memory };
            let update = attention_reference(
                weights,
                &format!("{stem}.{role}"),
                DECODER_HEADS,
                &normalized,
                inputs,
                keep,
            );
            rows.iter_mut().zip(update).for_each(|(row, update)| {
                row.iter_mut()
                    .zip(update)
                    .for_each(|(val, delta)| *val += delta);
            });
        }
        for x in &mut rows {
            let x_norm = norm(weights, &format!("{stem}.final_layer_norm"), x, EPS);
            let up: Vec<_> = project(weights, &format!("{stem}.fc1"), &x_norm)
                .into_iter()
                .map(gelu_exact)
                .collect();
            x.iter_mut()
                .zip(project(weights, &format!("{stem}.fc2"), &up))
                .for_each(|(v, update)| *v += update);
        }
    }
    let head = &weights[if tied { EMBEDDING } else { OUT }].values;
    rows.iter()
        .flat_map(|x| {
            let x = norm(weights, "model.decoder.layer_norm", x, EPS);
            head.chunks_exact(HIDDEN)
                .map(move |row| row.iter().zip(&x).map(|(a, b)| a * b).sum())
        })
        .collect()
}

fn reference(weights: &Weights, features: &[f32]) -> Vec<f32> {
    encoder_rows(weights, features, POSITIONS)
        .iter()
        .flat_map(|row| norm(weights, "layer_norm", row, EPS))
        .collect()
}

fn encoder_rows(weights: &Weights, features: &[f32], valid: usize) -> Vec<Vec<f32>> {
    let x = conv(weights, "conv1", features, FRAMES, 1);
    let x = conv(weights, "conv2", &x, FRAMES, 2);
    let table = &weights["embed_positions.weight"].values;
    let mut rows: Vec<Vec<f32>> = (0..POSITIONS)
        .map(|t| {
            (0..HIDDEN)
                .map(|c| x[c * POSITIONS + t] + table[t * HIDDEN + c])
                .collect()
        })
        .collect();
    for i in 0..LAYERS {
        let name = |role: &str| format!("layers.{i}.{role}");
        let normalized: Vec<_> = rows
            .iter()
            .map(|row| norm(weights, &name("self_attn_layer_norm"), row, EPS))
            .collect();
        let attended = attention_reference(
            weights,
            &name("self_attn"),
            HEADS,
            &normalized,
            &normalized[..valid],
            None,
        );
        for (row, attended) in rows.iter_mut().zip(attended) {
            for (x, update) in row.iter_mut().zip(attended) {
                *x += update;
            }
            let normalized = norm(weights, &name("final_layer_norm"), row, EPS);
            let activated: Vec<_> = project(weights, &name("fc1"), &normalized)
                .into_iter()
                .map(gelu_exact)
                .collect();
            let update = project(weights, &name("fc2"), &activated);
            for (x, update) in row.iter_mut().zip(update) {
                *x += update;
            }
        }
    }
    rows
}

#[test]
fn audioflamingo3_uses_prefix_key_lengths_and_pools_before_norm() {
    let root = tempfile::tempdir().unwrap();
    let weights = fixture();
    let config = json!({
        "model_type": "audioflamingo3", "dtype": "float32",
        "architectures": ["AudioFlamingo3ForConditionalGeneration"],
        "audio_config": {
            "model_type": "audioflamingo3_encoder", "hidden_size": HIDDEN,
            "num_attention_heads": HEADS, "num_hidden_layers": LAYERS, "intermediate_size": FF,
            "num_mel_bins": MEL, "max_source_positions": POSITIONS,
        },
    });
    let prefix = "audio_tower.";
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config,
        |name| Some(format!("{prefix}{name}")),
        &[("projector.weight", &[1], &[1.])],
    );
    fs::rename(
        root.path().join("model.safetensors"),
        root.path().join("audio.safetensors"),
    )
    .unwrap();
    let mut index: serde_json::Map<_, _> = weights
        .keys()
        .map(|key| (format!("{prefix}{key}"), json!("audio.safetensors")))
        .collect();
    index.insert("projector.weight".into(), json!("audio.safetensors"));
    index.insert(
        "language_model.weight".into(),
        json!("not-needed.safetensors"),
    );
    fs::write(
        root.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map":index})).unwrap(),
    )
    .unwrap();
    let imported = import_audioflamingo3_encoder_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!(imported.output_frames, POSITIONS / 2);
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain())
    );
    assert!(
        imported
            .weights
            .named_initializer("projector.weight")
            .is_none()
    );
    let conv = imported
        .weights
        .named_initializer("audio_tower.conv1.weight")
        .unwrap();
    assert!(
        imported
            .weights
            .external_mmap_provenance(conv.weight())
            .is_some()
    );
    let features: Vec<_> = (0..2 * MEL * FRAMES)
        .map(|i| (i as f32 * 0.39).sin())
        .collect();
    let valid_frames = [3usize, FRAMES];
    let mask: Vec<_> = valid_frames
        .into_iter()
        .flat_map(|n| (0..FRAMES).map(move |i| i64::from(i < n)))
        .collect();
    let expected: Vec<_> = features
        .chunks_exact(MEL * FRAMES)
        .zip(valid_frames)
        .flat_map(|(frame, length)| {
            encoder_rows(&weights, frame, length.div_ceil(2))
                .chunks_exact(2)
                .flat_map(|rows| {
                    let mean: Vec<_> = rows[0]
                        .iter()
                        .zip(&rows[1])
                        .map(|(a, b)| (a + b) * 0.5)
                        .collect();
                    norm(&weights, "layer_norm", &mean, EPS)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut session = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let input = Tensor::from_f32(&[2, MEL, FRAMES], &features).unwrap();
    let keep = Tensor::from_i64(&[2, FRAMES], &mask).unwrap();
    let out = session
        .run(&[("input_features", &input), ("input_features_mask", &keep)])
        .unwrap();
    assert_eq!(out[0].shape, [2, POSITIONS / 2, HIDDEN]);
    for (got, want) in out[0].to_vec_f32().iter().zip(expected) {
        assert!((got - want).abs() < 4e-4, "{got} vs {want}");
    }
}

#[test]
fn audioflamingo3_projector_packs_valid_bf16_rows_in_batch_order() {
    const PREFIX: &str = "multi_modal_projector.";
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "audioflamingo3", "dtype": "float32",
        "architectures": ["AudioFlamingo3ForConditionalGeneration"],
        "audio_config": {"model_type": "audioflamingo3_encoder", "hidden_size": 2, "max_source_positions": 4},
        "text_config": {"hidden_size": 2}, "projector_bias": true, "projector_hidden_act": "gelu"
    });
    let tensors: [(&str, &[usize], &[f32]); 4] = [
        ("linear_1.weight", &[2, 2], &[0.75, -0.5, 0.5, 0.25]),
        ("linear_1.bias", &[2], &[0.25, -0.125]),
        ("linear_2.weight", &[2, 2], &[0.5, 0.25, -0.5, 1.]),
        ("linear_2.bias", &[2], &[-0.5, 0.125]),
    ];
    let encode = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
            .collect()
    };
    let mut body = Vec::new();
    let mut header = serde_json::Map::new();
    let mut index = serde_json::Map::new();
    for (role, shape, data) in tensors {
        let key = format!("{PREFIX}{role}");
        let start = body.len();
        body.extend(encode(data));
        header.insert(
            key.clone(),
            json!({"dtype":"BF16","shape":shape,"data_offsets":[start,body.len()]}),
        );
        index.insert(key, json!("projector.safetensors"));
    }
    index.insert(
        "audio_tower.conv1.weight".into(),
        json!("not-needed.safetensors"),
    );
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    fs::write(
        root.path().join("projector.safetensors"),
        [(header.len() as u64).to_le_bytes().to_vec(), header, body].concat(),
    )
    .unwrap();
    fs::write(
        root.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map":index})).unwrap(),
    )
    .unwrap();
    fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    let imported = import_audioflamingo3_projector_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!(imported.mel_frames, 8);
    assert_eq!(imported.dtype, DataType::BFloat16);
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain())
    );
    assert!(
        imported
            .weights
            .named_initializer("audio_tower.conv1.weight")
            .is_none()
    );
    for (role, _, values) in tensors {
        let bound = imported
            .weights
            .named_initializer(&format!("{PREFIX}{role}"))
            .unwrap();
        assert!(
            imported
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
        assert_eq!(bound.weight().dtype(), DataType::BFloat16);
        assert_eq!(
            imported.weights.bytes(bound.weight()).unwrap(),
            encode(values)
        );
    }
    let rows = [1., 2., 9., 8., -9., -8., 8., 9., 2., -1., -2., 1.];
    let features = Tensor::from_raw(DataType::BFloat16, vec![3, 2, 2], &encode(&rows)).unwrap();
    let mask = |lengths: [usize; 3]| {
        let bits: Vec<_> = lengths
            .into_iter()
            .flat_map(|n| (0..8).map(move |i| i64::from(i < n)))
            .collect();
        Tensor::from_i64(&[3, 8], &bits).unwrap()
    };
    let round = |x| bf16::from_f32(x).to_f32();
    let expected: Vec<_> = [0, 4, 5]
        .into_iter()
        .flat_map(|i| {
            let (x, y) = (rows[2 * i], rows[2 * i + 1]);
            let a = round(gelu_exact(round(0.75 * x - 0.5 * y + 0.25)));
            let b = round(gelu_exact(round(0.5 * x + 0.25 * y - 0.125)));
            [round(0.5 * a + 0.25 * b - 0.5), round(-0.5 * a + b + 0.125)]
        })
        .collect();
    let mut session = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let run = |session: &mut InferenceSession, lengths| {
        session
            .run(&[
                ("audio_features", &features),
                ("input_features_mask", &mask(lengths)),
            ])
            .unwrap()
    };
    let out = run(&mut session, [3, 1, 8]);
    assert_eq!(out[0].shape, [3, 2]);
    for (bytes, want) in out[0].as_bytes().chunks_exact(2).zip(expected) {
        let got = bf16::from_le_bytes(bytes.try_into().unwrap()).to_f32();
        assert!((got - want).abs() < 0.005, "{got} vs {want}");
    }
    assert_eq!(run(&mut session, [1, 1, 1])[0].shape, [0, 2]);
}

#[test]
fn whisper_cached_decoder_matches_scalar_with_original_tied_or_independent_head() {
    let tokens = [2, 1, 4, 6];
    let mask = [1, 0, 1, 1];
    let features: Vec<_> = (0..MEL * FRAMES)
        .map(|i| (i as f32 * 0.29).sin() * 0.8 - 0.15)
        .collect();
    for tied in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let weights = decoder_fixture(tied);
        let shared = &weights[EMBEDDING];
        let aliases = [(OUT, shared.shape.as_slice(), shared.values.as_slice())];
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &decoder_config(tied),
            |name| {
                Some(if name.starts_with("model.decoder.") || name == OUT {
                    name.to_owned()
                } else {
                    format!("{PREFIX}{name}")
                })
            },
            if tied { &aliases } else { &[] },
        );
        let imported = import_whisper_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions {
                context_limit: NonZeroUsize::new(5),
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.max_target_positions, 5);
        assert_eq!(imported.decoder_start_token_id, 2);
        assert_eq!(imported.vocab_size, VOCAB);
        let graph = imported.decoder.graph();
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|n| n.is_default_domain()));
        assert_eq!(
            imported.decoder_weights.named_initializer(OUT).is_none(),
            tied
        );
        let file = fs::read(root.path().join("model.safetensors")).unwrap();
        let header_end = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..header_end]).unwrap();
        for (name, tensor) in weights
            .iter()
            .filter(|(name, _)| name.starts_with("model.decoder.") || *name == OUT)
        {
            let bound = imported.decoder_weights.named_initializer(name).unwrap();
            let (_, offset, len) = imported
                .decoder_weights
                .external_mmap_provenance(bound.weight())
                .unwrap();
            let start = header[name]["data_offsets"][0].as_u64().unwrap() as usize;
            assert_eq!((offset, len), (header_end + start, tensor.values.len() * 4));
            assert_eq!(bound.weight().dims(), tensor.shape);
        }
        let bindings = imported.decoder.kv_feedback().unwrap();
        assert_eq!(bindings.len(), LAYERS);
        assert!(bindings.iter().all(|pair| pair.capacity.get() == 5));
        let mut encoder = InferenceSession::builder()
            .model_graph(imported.encoder.graph, imported.encoder.weights)
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let features = Tensor::from_f32(&[1, MEL, FRAMES], &features).unwrap();
        let encoded = encoder
            .run(&[("input_features", &features)])
            .unwrap()
            .remove(0);
        let expected = decoder_reference(&weights, &encoded.to_vec_f32(), &tokens, &mask, tied);
        let graph = imported.decoder.into_parts().0;
        let width = HIDDEN / DECODER_HEADS;
        for optimization in ["none", "all"] {
            let mut decoder = InferenceSession::builder()
                .model_graph(graph.clone(), imported.decoder_weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            assert!(
                decoder
                    .inputs()
                    .iter()
                    .all(|p| p.name != "encoder_attention_mask")
            );
            let outputs: Vec<_> = decoder.outputs().iter().map(|p| p.name.clone()).collect();
            let mut past = BTreeMap::new();
            for i in 0..LAYERS {
                for role in ["key", "value"] {
                    past.insert(
                        format!("past_key_values.{i}.{role}"),
                        Tensor::zeros(DataType::Float32, vec![1, DECODER_HEADS, 0, width]).unwrap(),
                    );
                }
            }
            for (start, end) in [(0, 2), (2, 3), (3, 4)] {
                let ids = Tensor::from_i64(&[1, end - start], &tokens[start..end]).unwrap();
                let mask = Tensor::from_i64(&[1, end], &mask[..end]).unwrap();
                let mut feeds = vec![
                    ("decoder_input_ids", &ids),
                    ("decoder_attention_mask", &mask),
                    ("encoder_hidden_states", &encoded),
                ];
                feeds.extend(past.iter().map(|(name, t)| (name.as_str(), t)));
                let result = decoder.run(&feeds).unwrap();
                assert_eq!(result.len(), 1 + 2 * LAYERS);
                for (name, actual) in outputs.iter().zip(result) {
                    if name == "logits" {
                        assert_eq!(actual.shape, [1, end - start, VOCAB]);
                        for (a, b) in actual
                            .to_vec_f32()
                            .iter()
                            .zip(&expected[start * VOCAB..end * VOCAB])
                        {
                            assert!(
                                (a - b).abs() < 5e-5,
                                "{optimization} {start}..{end}: Native={a}, scalar={b}"
                            );
                        }
                    } else {
                        assert_eq!(actual.shape, [1, DECODER_HEADS, end, width]);
                        let input = name.replacen("present.", "past_key_values.", 1);
                        if start > 0 {
                            for (previous, next) in past[&input]
                                .to_vec_f32()
                                .chunks_exact(start * width)
                                .zip(actual.to_vec_f32().chunks_exact(end * width))
                            {
                                assert_eq!(previous, &next[..start * width]);
                            }
                        }
                        past.insert(input, actual);
                    }
                }
            }
        }
    }
}

#[test]
fn whisper_cached_import_rejects_bias_on_original_biasless_key_projection() {
    let root = tempfile::tempdir().unwrap();
    let weights = decoder_fixture(true);
    let key = "model.decoder.layers.0.encoder_attn.k_proj.bias";
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &decoder_config(true),
        |name| {
            Some(if name.starts_with("model.decoder.") {
                name.to_owned()
            } else {
                format!("{PREFIX}{name}")
            })
        },
        &[(key, &[HIDDEN], &[0.; HIDDEN])],
    );
    let Err(err) =
        import_whisper_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("cached import must not invent a key projection bias");
    };
    assert!(format!("{err:#}").contains(key));
}

#[test]
fn whisper_log_mel_graph_matches_multibatch_scalar_reference_and_original_ranges() {
    let root = tempfile::tempdir().unwrap();
    let weights = fixture();
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config(),
        |name| Some(format!("{PREFIX}{name}")),
        &[("model.decoder.embed_tokens.weight", &[1], &[0.25])],
    );
    let imported = import(root.path());
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain())
    );
    assert_eq!(imported.graph.inputs().len(), 1);
    assert_eq!(imported.graph.outputs().len(), 1);
    assert_eq!(
        imported
            .graph
            .value(imported.graph.outputs()[0])
            .name
            .as_deref(),
        Some("last_hidden_state")
    );
    let file = fs::read(root.path().join("model.safetensors")).unwrap();
    let header_end = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&file[8..header_end]).unwrap();
    for (name, tensor) in &weights {
        let key = format!("{PREFIX}{name}");
        let bound = imported.weights.named_initializer(&key).unwrap();
        let (_, offset, length) = imported
            .weights
            .external_mmap_provenance(bound.weight())
            .unwrap();
        let start = header[&key]["data_offsets"][0].as_u64().unwrap() as usize;
        let end = header[&key]["data_offsets"][1].as_u64().unwrap() as usize;
        assert_eq!((offset, length), (header_end + start, end - start), "{key}");
        assert_eq!(bound.weight().dims(), tensor.shape.as_slice());
        assert_eq!(bound.weight().dtype(), DataType::Float32);
        assert_eq!(
            imported.weights.bytes(bound.weight()).unwrap(),
            &file[offset..offset + length]
        );
    }
    assert!(
        imported
            .weights
            .named_initializer("model.decoder.embed_tokens.weight")
            .is_none()
    );
    let features: Vec<_> = (0..2 * MEL * FRAMES)
        .map(|i| ((i * 13 + i / FRAMES * 7) % 37) as f32 * 0.09 - 1.4)
        .collect();
    let expected: Vec<_> = features
        .chunks_exact(MEL * FRAMES)
        .flat_map(|x| reference(&weights, x))
        .collect();
    for optimization in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(imported.graph.clone(), imported.weights.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", optimization)
            .build()
            .unwrap();
        let input = Tensor::from_f32(&[2, MEL, FRAMES], &features).unwrap();
        let output = session.run(&[("input_features", &input)]).unwrap();
        assert_eq!(output[0].shape, [2, POSITIONS, HIDDEN]);
        for (i, (actual, expected)) in output[0].to_vec_f32().iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() < 4e-4,
                "{optimization}, {i}: {actual} vs {expected}"
            );
        }
        let short = Tensor::from_f32(&[1, MEL, FRAMES - 1], &[0.; MEL * (FRAMES - 1)]).unwrap();
        assert!(session.run(&[("input_features", &short)]).is_err());
    }
}

#[test]
fn moss_release_audio_tower_retains_bfloat16_weights_and_matches_log_mel_reference() {
    const PREFIX: &str = "model.whisper_encoder.";
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type": "moss_transcribe_diarize",
        "architectures": ["MossTranscribeDiarizeForConditionalGeneration"],
        "dtype": "bfloat16",
        "audio_config": {
            "model_type": "moss_transcribe_diarize_audio",
            "hidden_size": HIDDEN, "num_mel_bins": MEL, "max_source_positions": POSITIONS,
            "num_attention_heads": HEADS, "intermediate_size": FF, "num_hidden_layers": LAYERS,
        },
        "auto_map": {
            "AutoConfig": "configuration_moss_transcribe_diarize.MossTranscribeDiarizeConfig",
            "AutoModel": "modeling_moss_transcribe_diarize.MossTranscribeDiarizeModel",
            "AutoModelForCausalLM": "modeling_moss_transcribe_diarize.MossTranscribeDiarizeForConditionalGeneration",
            "AutoProcessor": "processing_moss_transcribe_diarize.MossTranscribeDiarizeProcessor",
        },
    });
    let weights = fixture();
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (role, tensor) in &weights {
        let start = data.len();
        data.extend(
            tensor
                .values
                .iter()
                .flat_map(|&x| bf16::from_f32(x).to_le_bytes()),
        );
        header.insert(
            format!("{PREFIX}{role}"),
            json!({
                "dtype": "BF16", "shape": tensor.shape, "data_offsets": [start, data.len()]
            }),
        );
    }
    let unrelated = "model.language_model.embed_tokens.weight";
    header.insert(
        unrelated.into(),
        json!({
            "dtype": "BF16", "shape": [1], "data_offsets": [data.len(), data.len() + 2]
        }),
    );
    data.extend(bf16::ONE.to_le_bytes());
    let mut file_header = serde_json::to_vec(&header).unwrap();
    file_header.resize(file_header.len().next_multiple_of(8), b' ');
    let offset = 8 + file_header.len();
    let file = [
        (file_header.len() as u64).to_le_bytes().to_vec(),
        file_header,
        data,
    ]
    .concat();
    fs::write(root.path().join("model.safetensors"), &file).unwrap();
    let config_path = root.path().join("config.json");
    fs::write(&config_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let import = || {
        import_moss_transcribe_diarize_audio_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let imported = import().unwrap();
    assert_eq!(
        (imported.dtype, imported.mel_bins, imported.mel_frames),
        (DataType::BFloat16, MEL, FRAMES)
    );
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain())
    );
    assert!(imported.weights.named_initializer(unrelated).is_none());
    for (key, metadata) in header.iter().filter(|(key, _)| key.starts_with(PREFIX)) {
        let weight = imported.weights.named_initializer(key).unwrap();
        let (_, start, len) = imported
            .weights
            .external_mmap_provenance(weight.weight())
            .unwrap();
        let offsets = &metadata["data_offsets"];
        assert_eq!(
            (start, start + len),
            (
                offset + offsets[0].as_u64().unwrap() as usize,
                offset + offsets[1].as_u64().unwrap() as usize
            )
        );
        assert_eq!(weight.weight().dtype(), DataType::BFloat16);
        assert_eq!(
            imported.weights.bytes(weight.weight()).unwrap(),
            &file[start..start + len]
        );
    }

    let features: Vec<_> = (0..MEL * FRAMES).map(|i| (i as f32 - 12.) / 8.).collect();
    let input = Tensor::from_raw(
        DataType::BFloat16,
        vec![1, MEL, FRAMES],
        &features
            .iter()
            .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let output = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap()
        .run(&[("input_features", &input)])
        .unwrap();
    assert_eq!(output[0].shape, [1, POSITIONS, HIDDEN]);
    assert_eq!(output[0].dtype, DataType::BFloat16);
    for (i, (actual, expected)) in output[0]
        .as_bytes()
        .chunks_exact(2)
        .map(|bytes| bf16::from_le_bytes(bytes.try_into().unwrap()).to_f32())
        .zip(reference(&weights, &features))
        .enumerate()
    {
        assert!(
            (actual - expected).abs() < 0.04,
            "row element {i}: {actual} vs {expected}"
        );
    }

    cfg["auto_map"]["AutoModel"] = json!("custom.Unsupported");
    fs::write(&config_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let error = import().err().expect("reject a custom Python mapping");
    assert!(format!("{error:#}").contains("auto_map differs"));
}

#[test]
fn moss_projector_rounds_each_chunk_to_a_group_without_erasing_encoded_tail() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "moss_transcribe_diarize", "dtype": "float32",
        "architectures": ["MossTranscribeDiarizeForConditionalGeneration"],
        "audio_config": {"model_type": "moss_transcribe_diarize_audio", "hidden_size": 2, "max_source_positions": 4},
        "text_config": {"hidden_size": 3, "rms_norm_eps": 0.002},
        "audio_merge_size": 2, "projector_bias": true, "projector_hidden_act": "silu",
    });
    let params = [
        (
            "linear_1.weight",
            vec![3, 4],
            vec![0.5, -0.5, 1., 0.25, 1., 0.5, 0., 0.75, 0., 0.5, -0.5, 1.],
        ),
        ("linear_1.bias", vec![3], vec![0.125, -0.25, 0.375]),
        (
            "linear_2.weight",
            vec![3, 3],
            vec![1., 0.5, 0., -0.25, 0.5, 1., 0., -0.25, 1.],
        ),
        ("linear_2.bias", vec![3], vec![0.25, 0.125, -0.25]),
        ("norm.weight", vec![3], vec![1., 0.5, 1.25]),
        ("norm.bias", vec![3], vec![0.25, 0.5, -0.125]),
    ];
    let weights: Weights = params
        .into_iter()
        .map(|(key, shape, values)| (key.into(), SourceTensor { shape, values }))
        .collect();
    let input_rows = [
        1., 2., 3., 4., 99., 98., 97., 96., 5., 7., 11., 13., 17., 19., 23., 29.,
    ];
    let mut expected = Vec::new();
    for i in [0, 2, 3] {
        let row = &input_rows[i * 4..i * 4 + 4];
        let up: Vec<_> = project(&weights, "linear_1", row)
            .into_iter()
            .map(|x| x / (1. + (-x).exp()))
            .collect();
        expected.extend(norm(
            &weights,
            "norm",
            &project(&weights, "linear_2", &up),
            0.002,
        ));
    }
    for legacy in [false, true] {
        let prefix = if legacy {
            "model.vq_adaptor.layers."
        } else {
            "model.multi_modal_projector."
        };
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &cfg,
            |key| {
                let role = if legacy {
                    key.replace("linear_1", "0")
                        .replace("linear_2", "2")
                        .replace("norm", "3")
                } else {
                    key.to_owned()
                };
                Some(format!("{prefix}{role}"))
            },
            &[("model.language_model.embed_tokens.weight", &[1], &[1.])],
        );
        let model = import_moss_transcribe_diarize_projector_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap();
        let original = format!("{prefix}{}.weight", if legacy { "0" } else { "linear_1" });
        let weight = model.weights.named_initializer(&original).unwrap();
        assert!(
            model
                .weights
                .external_mmap_provenance(weight.weight())
                .is_some()
        );
        assert!(
            model
                .weights
                .named_initializer("model.language_model.embed_tokens.weight")
                .is_none()
        );
        let mut session = InferenceSession::builder()
            .model_graph(model.graph, model.weights)
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let features = Tensor::from_f32(&[2, 4, 2], &input_rows).unwrap();
        let mask =
            Tensor::from_i64(&[2, 8], &[1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]).unwrap();
        let out = session
            .run(&[
                ("audio_features", &features),
                ("input_features_mask", &mask),
            ])
            .unwrap();
        assert_eq!(out[0].shape, [3, 3]);
        for (got, want) in out[0].to_vec_f32().iter().zip(&expected) {
            assert!((got - want).abs() < 5e-5, "{got} vs {want}");
        }
    }
}

#[test]
fn whisper_float16_retains_narrow_parameters_and_clips_overflow_before_final_norm() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config();
    cfg["torch_dtype"] = json!("float16");
    cfg["architectures"] = json!(["WhisperEncoder"]);
    fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    let mut weights = fixture();
    for tensor in weights.values_mut() {
        tensor.values.fill(0.);
    }
    weights
        .get_mut("layer_norm.weight")
        .unwrap()
        .values
        .fill(1.);
    let positions = [256., -256., 16., -16., 32., -32.];
    weights.get_mut("embed_positions.weight").unwrap().values = positions.repeat(POSITIONS);
    weights.get_mut("layers.0.fc2.bias").unwrap().values[..2].copy_from_slice(&[65504., -65504.]);
    let mut header = serde_json::Map::new();
    let mut body = Vec::new();
    for (name, tensor) in &weights {
        let start = body.len();
        body.extend(
            tensor
                .values
                .iter()
                .flat_map(|&x| f16::from_f32(x).to_le_bytes()),
        );
        header.insert(
            name.clone(),
            json!({
                "dtype": "F16", "shape": tensor.shape, "data_offsets": [start, body.len()],
            }),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let file = [(header.len() as u64).to_le_bytes().to_vec(), header, body].concat();
    fs::write(root.path().join("model.safetensors"), file).unwrap();
    let imported = import(root.path());
    assert_eq!(imported.dtype, DataType::Float16);
    let key = "embed_positions.weight";
    let bound = imported.weights.named_initializer(key).unwrap();
    assert_eq!(bound.weight().dtype(), DataType::Float16);
    assert_eq!(
        imported.weights.bytes(bound.weight()).unwrap(),
        weights[key]
            .values
            .iter()
            .flat_map(|&x| f16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>()
    );
    let tensor = Tensor::from_raw(
        DataType::Float16,
        vec![1, MEL, FRAMES],
        &[0; MEL * FRAMES * 2],
    )
    .unwrap();
    let y = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap()
        .run(&[("input_features", &tensor)])
        .unwrap();
    assert_eq!(y[0].shape, [1, POSITIONS, HIDDEN]);
    assert_eq!(y[0].dtype, DataType::Float16);
    let mut clipped = positions;
    let max = f16::from_f32(65_504. - 1_000.).to_f32();
    clipped[..2].copy_from_slice(&[max, -max]);
    let want = norm(&weights, "layer_norm", &clipped, EPS);
    for (i, bytes) in y[0].as_bytes().chunks_exact(2).enumerate() {
        let got = f16::from_le_bytes(bytes.try_into().unwrap()).to_f32();
        assert!(
            (got - want[i % HIDDEN]).abs() < 1e-3,
            "{i}: {got} vs {want:?}"
        );
    }
}

#[test]
fn whisper_rejects_unsupported_activation_shape_and_extra_encoder_parameters() {
    let root = tempfile::tempdir().unwrap();
    let mut weights = fixture();
    let mut wrong_activation = config();
    wrong_activation["activation_function"] = json!("gelu_fast");
    type ExtraTensor<'a> = (&'a str, &'a [usize], &'a [f32]);
    let cases: [(_, &str, &[ExtraTensor<'_>]); 3] = [
        (wrong_activation, "activation_function", &[]),
        (
            config(),
            "has no role",
            &[(
                "model.encoder.layers.0.self_attn.k_proj.bias",
                &[HIDDEN],
                &[0.; HIDDEN],
            )],
        ),
        (config(), "conv1.weight", &[]),
    ];
    for (i, (cfg, message, extra)) in cases.into_iter().enumerate() {
        if i == 2 {
            weights.get_mut("conv1.weight").unwrap().shape.swap(0, 1);
        }
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &cfg,
            |name| Some(format!("{PREFIX}{name}")),
            extra,
        );
        let error = import_whisper_encoder_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("reject unsupported Whisper checkpoint");
        assert!(format!("{error:#}").contains(message), "{error:#}");
    }
}

fn import(root: &Path) -> onnx_transformers_importer::ImportedWhisperEncoder {
    import_whisper_encoder_checkpoint(root, Arc::new(Admission), ImportOptions::default())
        .unwrap_or_else(|error| panic!("{error:#}"))
}
