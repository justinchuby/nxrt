use super::{Admission, SourceTensor, Weights, gelu_exact, linear};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_metadata::{LiteralValue, ScalarValue, TensorDimension};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_muse_spark_audio_checkpoint};
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

const PATCH: [usize; 2] = [2, 3];
const WIDTH: [usize; 2] = [3, 4];
const KERNEL: usize = 3;
const OUTPUT: usize = 5;
const EPS: f32 = 1e-6;
const BATCH: usize = 2;
const SAMPLES: usize = 24;
const PREFIX: &str = "model.audio_tower.";

fn narrow(value: f32, dtype: DataType) -> f32 {
    if dtype == DataType::BFloat16 {
        bf16::from_f32(value).to_f32()
    } else {
        value
    }
}

fn fixture(dtype: DataType) -> Weights {
    let mut weights = Weights::new();
    let mut state = 0x4408_6d9a_u32;
    let mut put = |name: String, shape: &[usize], unit: bool| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                narrow(
                    (state >> 24) as f32 * (0.86 / 255.) - 0.43 + if unit { 1. } else { 0. },
                    dtype,
                )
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
    let mut input = 1;
    for (i, (&patch, &width)) in PATCH.iter().zip(&WIDTH).enumerate() {
        let embed = format!("layers.{i}.patch_embedder");
        let conv = format!("layers.{i}.conv_blocks.0");
        let inner = width * 3 / 2;
        put(format!("{embed}.norm.weight"), &[width], true);
        put(format!("{conv}.norm.weight"), &[width], true);
        put(format!("{conv}.conv.weight"), &[width, 1, KERNEL], false);
        put(format!("{conv}.conv.bias"), &[width], false);
        for (role, out, dim) in [
            (format!("{embed}.proj"), width, input * patch),
            (format!("{conv}.mlp.fc1"), inner, width),
            (format!("{conv}.mlp.fc2"), width, inner),
        ] {
            put(format!("{role}.weight"), &[out, dim], false);
            put(format!("{role}.bias"), &[out], false);
        }
        input = width;
    }
    put("norm.weight".into(), &[input], true);
    put("proj.weight".into(), &[OUTPUT, input], false);
    put("proj.bias".into(), &[OUTPUT], false);
    put("post_proj_norm.weight".into(), &[OUTPUT], true);
    weights
}

fn encode(values: &[f32], dtype: DataType) -> Vec<u8> {
    if dtype == DataType::BFloat16 {
        values
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect()
    } else {
        values.iter().flat_map(|&v| v.to_le_bytes()).collect()
    }
}

fn checkpoint(path: &Path, weights: &Weights, dtype: DataType, parent: bool) {
    let mut config = json!({
        "model_type":"muse_spark_audio", "patch_sizes":PATCH, "hidden_sizes":WIDTH,
        "num_hidden_layers":WIDTH.len(), "depths":[1,1], "mlp_ratio":1.5,
        "conv_kernel_size":KERNEL, "out_hidden_size":OUTPUT, "rms_norm_eps":EPS,
    });
    let (storage, declaration) = if dtype == DataType::BFloat16 {
        ("BF16", "bfloat16")
    } else {
        ("F32", "float32")
    };
    if parent {
        config = json!({
            "model_type":"muse_spark", "architectures":["MuseSparkForConditionalGeneration"],
            "audio_config":config, "dtype":declaration
        });
    } else {
        config["dtype"] = json!(declaration);
    }
    fs::write(
        path.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let mut header = serde_json::Map::new();
    let mut body = Vec::new();
    for (key, tensor) in weights {
        let start = body.len();
        body.extend(encode(&tensor.values, dtype));
        let name = if parent {
            format!("{PREFIX}{key}")
        } else {
            key.clone()
        };
        header.insert(
            name,
            json!({"dtype":storage, "shape":tensor.shape, "data_offsets":[start,body.len()]}),
        );
    }
    if parent {
        let start = body.len();
        body.extend(1.0_f32.to_le_bytes());
        header.insert(
            "model.language_model.norm.weight".into(),
            json!({
                "dtype":"F32", "shape":[1], "data_offsets":[start,body.len()]
            }),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(&header);
    file.extend(&body);
    fs::write(path.join("model.safetensors"), file).unwrap();
}

struct AudioTrace {
    rows: Vec<f32>,
    projected: Vec<Vec<Vec<f32>>>,
}

fn reference(w: &Weights, waveform: &[f32], dtype: DataType) -> AudioTrace {
    let rms = |role: &str, x: &[f32]| {
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + EPS).sqrt();
        w[&format!("{role}.weight")]
            .values
            .iter()
            .zip(x)
            .map(|(g, v)| narrow(g * (v / rms), dtype))
            .collect::<Vec<_>>()
    };
    let dense = |role: &str, x: &[f32]| {
        linear(w, role, x)
            .into_iter()
            .map(|v| narrow(v, dtype))
            .collect::<Vec<_>>()
    };
    let mut rows: Vec<_> = waveform.iter().map(|&v| vec![narrow(v, dtype)]).collect();
    let mut trace = Vec::new();
    for (i, (&patch, &width)) in PATCH.iter().zip(&WIDTH).enumerate() {
        let embed = format!("layers.{i}.patch_embedder");
        let block = format!("layers.{i}.conv_blocks.0");
        let projected: Vec<_> = rows
            .chunks_exact(patch)
            .map(|part| {
                let flat = part.concat();
                rms(
                    &format!("{embed}.norm"),
                    &dense(&format!("{embed}.proj"), &flat),
                )
            })
            .collect();
        let kernel = &w[&format!("{block}.conv.weight")].values;
        let bias = &w[&format!("{block}.conv.bias")].values;
        rows = projected
            .iter()
            .enumerate()
            .map(|(r, row)| {
                let conv: Vec<_> = (0..width)
                    .map(|c| {
                        let sum: f32 = kernel[c * KERNEL..][..KERNEL]
                            .iter()
                            .enumerate()
                            .map(|(k, weight)| {
                                if let Some(p) = (r + k).checked_sub(KERNEL - 1) {
                                    projected[p][c] * weight
                                } else {
                                    0.
                                }
                            })
                            .sum();
                        narrow(sum + bias[c], dtype)
                    })
                    .collect();
                let norm = rms(&format!("{block}.norm"), &conv);
                let inner: Vec<_> = dense(&format!("{block}.mlp.fc1"), &norm)
                    .into_iter()
                    .map(|v| narrow(gelu_exact(v), dtype))
                    .collect();
                let update = dense(&format!("{block}.mlp.fc2"), &inner);
                row.iter()
                    .zip(update)
                    .map(|(a, b)| narrow(a + b, dtype))
                    .collect()
            })
            .collect();
        trace.push(projected);
    }
    let rows = rows
        .iter()
        .flat_map(|row| rms("post_proj_norm", &dense("proj", &rms("norm", row))))
        .collect();
    AudioTrace {
        rows,
        projected: trace,
    }
}

fn close(tensor: &Tensor, wanted: &[f32], dtype: DataType) {
    assert_eq!(tensor.dtype, dtype);
    let actual = if dtype == DataType::BFloat16 {
        tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| bf16::from_le_bytes([pair[0], pair[1]]).to_f32())
            .collect()
    } else {
        tensor.to_vec_f32()
    };
    assert_eq!(actual.len(), wanted.len());
    for (i, (&a, &b)) in actual.iter().zip(wanted).enumerate() {
        let tolerance = if dtype == DataType::BFloat16 {
            0.006 + 0.008 * b.abs()
        } else {
            4e-5
        };
        assert!(
            (a - b).abs() <= tolerance,
            "{dtype:?} element {i}: {a} != {b}"
        );
    }
}

#[test]
fn muse_spark_audio_preserves_waveform_features_and_chronological_chunk_history() {
    for (dtype, parent) in [(DataType::Float32, false), (DataType::BFloat16, true)] {
        let root = tempfile::tempdir().unwrap();
        let fixture = fixture(dtype);
        checkpoint(root.path(), &fixture, dtype, parent);
        let import = |streaming| {
            import_muse_spark_audio_checkpoint(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
                streaming,
            )
            .unwrap_or_else(|e| panic!("{dtype:?} streaming={streaming}: {e:#}"))
        };
        let (stateless, streaming) = (import(false), import(true));
        assert_eq!(streaming.dtype, dtype);
        assert_eq!(streaming.samples_per_token, 6);
        assert!(stateless.artifact.state_groups().is_empty());
        let graph = streaming.artifact.graph();
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|n| n.is_default_domain()));
        assert!(
            streaming
                .weights
                .named_initializer("model.language_model.norm.weight")
                .is_none()
        );
        let key = "layers.0.patch_embedder.proj.weight";
        let key = if parent {
            format!("{PREFIX}{key}")
        } else {
            key.to_owned()
        };
        let weight = streaming.weights.named_initializer(&key).unwrap();
        let (_, _, bytes) = streaming
            .weights
            .external_mmap_provenance(weight.weight())
            .unwrap();
        assert_eq!(bytes, WIDTH[0] * PATCH[0] * if parent { 2 } else { 4 });

        let waveform: Vec<_> = (0..BATCH * SAMPLES)
            .map(|i| (i as f32 * 0.356).sin() + 0.07 * (i % 7) as f32)
            .collect();
        let trace: Vec<_> = waveform
            .chunks_exact(SAMPLES)
            .map(|p| reference(&fixture, p, dtype))
            .collect();
        let all: Vec<_> = trace.iter().flat_map(|b| b.rows.iter().copied()).collect();
        let ports: Vec<_> = streaming
            .artifact
            .state_groups()
            .iter()
            .flat_map(|g| &g.ports)
            .collect();
        assert_eq!(ports.len(), WIDTH.len());
        for optimization in ["none", "all"] {
            let make_session = |graph, weights| {
                InferenceSession::builder()
                    .model_graph(graph, weights)
                    .device(DevicePreference::Cpu)
                    .option("optimization", optimization)
                    .build()
                    .unwrap()
            };
            let mut plain = make_session(
                stateless.artifact.graph().clone(),
                stateless.weights.clone(),
            );
            let input =
                Tensor::from_raw(dtype, vec![BATCH, SAMPLES], &encode(&waveform, dtype)).unwrap();
            let y = plain.run(&[("input_values", &input)]).unwrap();
            assert_eq!(y[0].shape, [BATCH, 4, OUTPUT]);
            close(&y[0], &all, dtype);
            let mut session = make_session(graph.clone(), streaming.weights.clone());
            let mut carries: Vec<_> = ports
                .iter()
                .map(|p| {
                    let init = p.initializer.as_ref().unwrap();
                    assert_eq!(init.value, LiteralValue::Scalar(ScalarValue::Float(0.)));
                    let shape: Vec<_> = init
                        .contract
                        .shape
                        .iter()
                        .map(|d| match d {
                            TensorDimension::Symbol(_) => BATCH,
                            TensorDimension::Fixed(d) => usize::try_from(*d).unwrap(),
                            _ => panic!("unexpected waveform history shape: {d:?}"),
                        })
                        .collect();
                    let zero = vec![0.; shape.iter().product()];
                    Tensor::from_raw(dtype, shape, &encode(&zero, dtype)).unwrap()
                })
                .collect();
            let mut start = 0;
            for samples in [6, 12, 6] {
                let end = start + samples;
                let chunk: Vec<_> = waveform
                    .chunks_exact(SAMPLES)
                    .flat_map(|b| b[start..end].iter().copied())
                    .collect();
                let chunk =
                    Tensor::from_raw(dtype, vec![BATCH, samples], &encode(&chunk, dtype)).unwrap();
                let inputs: Vec<_> = std::iter::once(("input_values", &chunk))
                    .chain(
                        ports
                            .iter()
                            .zip(&carries)
                            .map(|(p, t)| (p.input.as_str(), t)),
                    )
                    .collect();
                let out = session.run(&inputs).unwrap();
                let named: BTreeMap<_, _> = session
                    .outputs()
                    .iter()
                    .map(|p| p.name.as_str())
                    .zip(out)
                    .collect();
                let hidden = &named["last_hidden_state"];
                let expected: Vec<_> = trace
                    .iter()
                    .flat_map(|b| b.rows[start / 6 * OUTPUT..end / 6 * OUTPUT].iter().copied())
                    .collect();
                assert_eq!(hidden.shape, [BATCH, samples / 6, OUTPUT]);
                close(hidden, &expected, dtype);
                for (stage, (&width, span)) in WIDTH.iter().zip([2, 6]).enumerate() {
                    let state = &named[format!("present_waveform.{stage}.0").as_str()];
                    assert_eq!(state.shape, [BATCH, width, KERNEL - 1]);
                    let raw_tail: Vec<_> = trace
                        .iter()
                        .flat_map(|b| {
                            (0..width).flat_map(move |c| {
                                (0..KERNEL - 1).map(move |j| {
                                    (end / span + j)
                                        .checked_sub(KERNEL - 1)
                                        .map_or(0., |r| b.projected[stage][r][c])
                                })
                            })
                        })
                        .collect();
                    close(state, &raw_tail, dtype);
                }
                carries = ports
                    .iter()
                    .map(|p| named[p.output.as_str()].clone())
                    .collect();
                start = end;
            }
        }
    }
}
