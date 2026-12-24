use super::{
    Admission, EPSILON, HIDDEN, SourceTensor, VOCAB, Weights, add, write_mapped_checkpoint,
};
use half::bf16;
use nxrt_metadata::{LiteralValue, ScalarValue, TensorDimension};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_checkpoint, import_lfm3_checkpoint};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

const H: usize = HIDDEN;
const FF: usize = 6;
const KERNEL: usize = 3;
const WINDOW: usize = 2;
const WORDS: &str = "model.embed_tokens.weight";
const IDS: [i64; 5] = [1, 4, 0, 2, 3];

fn fixture(legacy: bool) -> Weights {
    let mut weights = Weights::new();
    let mut seed = 0x9ca9_e156_u32;
    let mut put = |name: String, shape: &[usize], center: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = center + (seed >> 24) as f32 * (0.92 / 255.) - 0.46;
                if legacy {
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
    put(WORDS.into(), &[VOCAB, H], 0.);
    put("model.embedding_norm.weight".into(), &[H], 1.);
    for i in 0..3 {
        let key = |role| format!("model.layers.{i}.{role}");
        for role in [
            "operator_norm",
            "post_operator_norm",
            "ffn_norm",
            "post_ffn_norm",
        ] {
            put(format!("{}.weight", key(role)), &[H], 1.);
        }
        for (role, shape) in [
            ("feed_forward.w1", [FF, H]),
            ("feed_forward.w2", [H, FF]),
            ("feed_forward.w3", [FF, H]),
        ] {
            put(format!("{}.weight", key(role)), &shape, 0.);
        }
        if i == 0 {
            put(key("conv.conv.weight"), &[H, 1, KERNEL], 0.);
            put(key("conv.in_proj.weight"), &[3 * H, H], 0.);
            put(key("conv.out_proj.weight"), &[H, H], 0.);
        } else {
            for role in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
            ] {
                put(format!("{}.weight", key(role)), &[H, H], 0.);
            }
            put(
                key(if legacy {
                    "self_attn.gate_proj.weight"
                } else {
                    "self_attn.g_proj.weight"
                }),
                &[1, H],
                0.,
            );
            put(key("self_attn.q_norm.weight"), &[H], 1.);
            put(key("self_attn.k_norm.weight"), &[H], 1.);
        }
    }
    weights
}

fn checkpoint(path: &Path, config: &Value, weights: &Weights, legacy: bool) {
    if !legacy {
        write_mapped_checkpoint(path, weights, config, |n| Some(n.into()), &[]);
        return;
    }
    fs::write(
        path.join("config.json"),
        serde_json::to_vec(config).unwrap(),
    )
    .unwrap();
    let mut header = serde_json::Map::new();
    let mut bytes = Vec::new();
    for (name, tensor) in weights {
        let start = bytes.len();
        bytes.extend(
            tensor
                .values
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes()),
        );
        header.insert(
            name.clone(),
            json!({"dtype":"BF16","shape":tensor.shape,"data_offsets":[start,bytes.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(&header);
    file.extend(&bytes);
    fs::write(path.join("model.safetensors"), file).unwrap();
}

fn project(w: &Weights, weight: &str, x: &[f32]) -> Vec<f32> {
    w[weight]
        .values
        .chunks_exact(x.len())
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn rms(w: &Weights, weight: &str, x: &[f32]) -> Vec<f32> {
    let inv = (x.iter().map(|x| x * x).sum::<f32>() / x.len() as f32 + EPSILON)
        .sqrt()
        .recip();
    w[weight]
        .values
        .iter()
        .zip(x)
        .map(|(scale, x)| scale * x * inv)
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

fn reference(w: &Weights, legacy: bool) -> (Vec<f32>, Vec<f32>) {
    let mut rows: Vec<_> = IDS
        .iter()
        .map(|&id| w[WORDS].values[id as usize * H..][..H].to_vec())
        .collect();
    for i in 0..3 {
        let key = |role| format!("model.layers.{i}.{role}.weight");
        let x: Vec<_> = rows
            .iter()
            .map(|row| rms(w, &key("operator_norm"), row))
            .collect();
        let operator = if i == 0 {
            let projected: Vec<_> = x
                .iter()
                .map(|row| project(w, &key("conv.in_proj"), row))
                .collect();
            let gate: Vec<_> = projected
                .iter()
                .map(|bcx| (0..H).map(|c| bcx[c] * bcx[2 * H + c]).collect::<Vec<_>>())
                .collect();
            let kernel = &w[&key("conv.conv")].values;
            projected
                .iter()
                .enumerate()
                .map(|(t, bcx)| {
                    let conv: Vec<_> = (0..H)
                        .map(|c| {
                            bcx[H + c]
                                * (0..KERNEL)
                                    .map(|k| {
                                        (t + k)
                                            .checked_sub(KERNEL - 1)
                                            .map_or(0., |p| gate[p][c] * kernel[c * KERNEL + k])
                                    })
                                    .sum::<f32>()
                        })
                        .collect();
                    project(w, &key("conv.out_proj"), &conv)
                })
                .collect::<Vec<_>>()
        } else {
            let rotate = |mut x: Vec<f32>, pos: usize| {
                let freqs = if i == 1 {
                    [1., 0.]
                } else {
                    [1., 1. / 25_f32.sqrt()]
                };
                for (j, f) in freqs.into_iter().enumerate() {
                    let (s, c) = (pos as f32 * f).sin_cos();
                    let (a, b) = (x[j], x[j + H / 2]);
                    x[j] = a * c - b * s;
                    x[j + H / 2] = b * c + a * s;
                }
                x
            };
            let qkv: Vec<_> = x
                .iter()
                .enumerate()
                .map(|(pos, x)| {
                    let q = rms(
                        w,
                        &key("self_attn.q_norm"),
                        &project(w, &key("self_attn.q_proj"), x),
                    );
                    let k = rms(
                        w,
                        &key("self_attn.k_norm"),
                        &project(w, &key("self_attn.k_proj"), x),
                    );
                    (
                        rotate(q, pos),
                        rotate(k, pos),
                        project(w, &key("self_attn.v_proj"), x),
                    )
                })
                .collect();
            x.iter()
                .enumerate()
                .map(|(t, row)| {
                    let q = &qkv[t].0;
                    let start = if i == 2 {
                        (t + 1).saturating_sub(WINDOW)
                    } else {
                        0
                    };
                    let visible = &qkv[start..=t];
                    let scores: Vec<_> = visible
                        .iter()
                        .map(|(_, k, _)| {
                            (q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / (H as f32).sqrt())
                                .exp()
                        })
                        .collect();
                    let sum: f32 = scores.iter().sum();
                    let gate = if legacy {
                        "self_attn.gate_proj"
                    } else {
                        "self_attn.g_proj"
                    };
                    let g = sigmoid(project(w, &key(gate), row)[0]);
                    let context: Vec<_> = (0..H)
                        .map(|j| {
                            g * scores
                                .iter()
                                .zip(visible)
                                .map(|(s, (_, _, v))| s * v[j] / sum)
                                .sum::<f32>()
                        })
                        .collect();
                    project(w, &key("self_attn.o_proj"), &context)
                })
                .collect::<Vec<_>>()
        };
        for (row, attn) in rows.iter_mut().zip(operator) {
            let mid = add(row, &rms(w, &key("post_operator_norm"), &attn));
            let n = rms(w, &key("ffn_norm"), &mid);
            let activation: Vec<_> = project(w, &key("feed_forward.w1"), &n)
                .into_iter()
                .zip(project(w, &key("feed_forward.w3"), &n))
                .map(|(g, up)| g * sigmoid(g) * up)
                .collect();
            let ff = project(w, &key("feed_forward.w2"), &activation);
            *row = add(&mid, &rms(w, &key("post_ffn_norm"), &ff));
        }
    }
    let hidden: Vec<_> = rows
        .iter()
        .flat_map(|x| rms(w, "model.embedding_norm.weight", x))
        .collect();
    let logits = hidden
        .chunks_exact(H)
        .flat_map(|x| project(w, WORDS, x))
        .collect();
    (logits, hidden)
}

fn compare(t: &Tensor, expected: &[f32], name: &str) {
    let actual = t.to_vec_f32();
    assert_eq!(actual.len(), expected.len(), "{name}");
    for (i, (a, &b)) in actual.into_iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 7e-5, "{name}[{i}]: Native={a}, scalar={b}");
    }
}

#[test]
fn lfm3_released_layout_preserves_zero_tail_rope_and_all_cache_kinds() {
    for legacy in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(legacy);
        let mut cfg = json!({
            "model_type":"lfm3", "architectures":["Lfm3ForCausalLM"],
            "dtype":if legacy { "bfloat16" } else { "float32" },
            "hidden_size":H, "intermediate_size":FF, "vocab_size":VOCAB,
            "head_dim":H, "num_attention_heads":1, "num_key_value_heads":1,
            "num_hidden_layers":3, "layer_types":["conv","full_attention","sliding_attention"],
            "max_position_embeddings":16, "sliding_window":WINDOW, "conv_L_cache":KERNEL,
            "rope_parameters":{
                "full_attention":{"rope_type":if legacy {"default"} else {"proportional"},"rope_theta":49.0,"partial_rotary_factor":0.5},
                "sliding_attention":{"rope_type":"default","rope_theta":25.0}
            },
        });
        if legacy {
            cfg["auto_map"] = json!({
                "AutoConfig":"configuration_lfm3.Lfm3Config",
                "AutoModel":"modeling_lfm3.Lfm3Model",
                "AutoModelForCausalLM":"modeling_lfm3.Lfm3ForCausalLM",
            });
        }
        checkpoint(root.path(), &cfg, &w, legacy);
        let importer = if legacy {
            import_lfm3_checkpoint
        } else {
            import_checkpoint
        };
        let m = importer(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("legacy={legacy}: {e:#}"));
        assert_eq!(m.model.graph.opset_import(""), Some(29));
        assert!(
            m.model
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        assert!(m.weights.named_initializer("lm_head.weight").is_none());
        let bound = m.weights.named_initializer(WORDS).unwrap();
        let (_, _, len) = m.weights.external_mmap_provenance(bound.weight()).unwrap();
        assert_eq!(len, VOCAB * H * if legacy { 2 } else { 4 });
        assert_eq!(m.model.decoder.state_groups.len(), 3);
        let ports: Vec<_> = m
            .model
            .decoder
            .state_groups
            .iter()
            .flat_map(|g| &g.ports)
            .collect();
        assert_eq!(ports.len(), 5);
        let (logits, hidden) = reference(&w, legacy);
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(m.model.graph.clone(), m.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let initial = || {
                ports
                    .iter()
                    .map(|p| {
                        let seed = p.initializer.as_ref().unwrap();
                        let shape: Vec<_> = seed
                            .contract
                            .shape
                            .iter()
                            .map(|d| {
                                let TensorDimension::Fixed(size) = d else {
                                    panic!("expected fixed LFM3 seed")
                                };
                                usize::try_from(*size).unwrap()
                            })
                            .collect();
                        let count = shape.iter().product();
                        if count != 0 {
                            assert_eq!(seed.value, LiteralValue::Scalar(ScalarValue::Float(0.)));
                        }
                        Tensor::from_f32(&shape, &vec![0.; count]).unwrap()
                    })
                    .collect::<Vec<_>>()
            };
            for chunks in [&[5][..], &[2, 1, 2][..]] {
                let mut start = 0;
                let mut past = initial();
                for &chunk in chunks {
                    let end = start + chunk;
                    let tokens = Tensor::from_i64(&[1, chunk], &IDS[start..end]).unwrap();
                    let positions: Vec<_> = (start as i64..end as i64).collect();
                    let positions = Tensor::from_i64(&[1, chunk], &positions).unwrap();
                    let inputs: Vec<_> = [("input_ids", &tokens), ("position_ids", &positions)]
                        .into_iter()
                        .chain(ports.iter().zip(&past).map(|(p, t)| (p.input.as_str(), t)))
                        .collect();
                    let out = session
                        .run(&inputs)
                        .unwrap_or_else(|e| panic!("{legacy} {optimization} step {start}: {e:#}"));
                    let named: BTreeMap<_, _> = session
                        .outputs()
                        .iter()
                        .map(|p| p.name.as_str())
                        .zip(out)
                        .collect();
                    compare(
                        &named["logits"],
                        &logits[start * VOCAB..end * VOCAB],
                        "logits",
                    );
                    compare(
                        &named["last_hidden_state"],
                        &hidden[start * H..end * H],
                        "hidden state",
                    );
                    for p in &ports {
                        let next = &named[p.output.as_str()];
                        match p.layer {
                            Some(0) => assert_eq!(next.shape, [1, H, KERNEL - 1]),
                            Some(1) => assert_eq!(next.shape, [1, 1, end, H]),
                            Some(2) => assert_eq!(next.shape, [1, 1, end.min(WINDOW), H]),
                            other => panic!("unexpected LFM3 state layer {other:?}"),
                        }
                    }
                    past = ports
                        .iter()
                        .map(|p| named[p.output.as_str()].clone())
                        .collect();
                    start = end;
                }
            }
        }
        if legacy {
            cfg["auto_map"]["AutoModelForCausalLM"] = json!("custom_model.UnregisteredDecoder");
            fs::write(
                root.path().join("config.json"),
                serde_json::to_vec(&cfg).unwrap(),
            )
            .unwrap();
            let Err(err) =
                import_lfm3_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            else {
                panic!("unexpected LFM3 mapping was admitted");
            };
            assert!(format!("{err:#}").contains("does not match the published LFM3 metadata"));
        }
    }
}
