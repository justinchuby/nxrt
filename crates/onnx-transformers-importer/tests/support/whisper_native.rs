use super::{Admission, SourceTensor, Weights, gelu_exact, norm, write_mapped_checkpoint};
use half::f16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_whisper_encoder_checkpoint};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const PREFIX: &str = "model.encoder.";
const MEL: usize = 3;
const POSITIONS: usize = 4;
const FRAMES: usize = 2 * POSITIONS;
const HIDDEN: usize = 6;
const HEADS: usize = 2;
const HEAD_WIDTH: usize = HIDDEN / HEADS;
const FF: usize = 5;
const LAYERS: usize = 2;
const EPS: f32 = 1e-5;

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

fn reference(weights: &Weights, features: &[f32]) -> Vec<f32> {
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
        let projections = |role: &str| {
            let path = name(role);
            normalized
                .iter()
                .map(|x| project(weights, &path, x))
                .collect::<Vec<_>>()
        };
        let query = projections("self_attn.q_proj");
        let key = projections("self_attn.k_proj");
        let value = projections("self_attn.v_proj");
        for (t, row) in rows.iter_mut().enumerate() {
            let mut attended = [0.; HIDDEN];
            for head in 0..HEADS {
                let offset = head * HEAD_WIDTH;
                let scale = (HEAD_WIDTH as f32).sqrt().recip();
                let scores: Vec<f32> = key
                    .iter()
                    .map(|k| {
                        (offset..offset + HEAD_WIDTH)
                            .map(|d| (query[t][d] * scale) * k[d])
                            .sum()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let probabilities: Vec<_> = scores.iter().map(|x| (x - max).exp()).collect();
                let z: f32 = probabilities.iter().sum();
                for (d, context) in attended
                    .iter_mut()
                    .enumerate()
                    .skip(offset)
                    .take(HEAD_WIDTH)
                {
                    *context = value
                        .iter()
                        .zip(&probabilities)
                        .map(|(v, p)| v[d] * (p / z))
                        .sum();
                }
            }
            let attended = project(weights, &name("self_attn.out_proj"), &attended);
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
    rows.iter()
        .flat_map(|row| norm(weights, "layer_norm", row, EPS))
        .collect()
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
