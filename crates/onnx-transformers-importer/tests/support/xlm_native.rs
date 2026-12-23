use super::{
    Admission, EPSILON, HEADS, HIDDEN, LAYERS, POSITIONS, SourceTensor, VOCAB, Weights, add,
    gelu_exact, linear, norm, write_mapped_checkpoint, write_mapped_checkpoint_with_positions,
};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, ImportedEncoderCheckpoint, XlmFeaturePorts, import_xlm_feature_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const FFN: usize = 4 * HIDDEN;
const IDS: [i64; 4] = [3, 2, 4, 1];
const PAD: i64 = 2;
const ORDER: [i64; 4] = [0, 1, 2, 3];

fn config(class: &str) -> Value {
    json!({
        "model_type": "xlm", "architectures": [class], "torch_dtype": "float32",
        "emb_dim": HIDDEN, "n_heads": HEADS, "n_layers": LAYERS, "vocab_size": VOCAB,
        "max_position_embeddings": POSITIONS, "layer_norm_eps": EPSILON,
        "pad_index": PAD, "pad_token_id": PAD, "n_langs": 1, "use_lang_emb": true
    })
}

fn fixture() -> Weights {
    let mut weights = Weights::new();
    let mut state = 0x7299_b997u32;
    let mut put = |name: String, shape: &[usize], shift: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 16) as f32 * (1.3 / 65535.) - 0.65 + shift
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
    put("embeddings.weight".into(), &[VOCAB, HIDDEN], 0.);
    put(
        "position_embeddings.weight".into(),
        &[POSITIONS, HIDDEN],
        0.,
    );
    put("layer_norm_emb.weight".into(), &[HIDDEN], 1.);
    put("layer_norm_emb.bias".into(), &[HIDDEN], 0.);
    for i in 0..LAYERS {
        for proj in ["q_lin", "k_lin", "v_lin", "out_lin"] {
            put(
                format!("attentions.{i}.{proj}.weight"),
                &[HIDDEN, HIDDEN],
                0.,
            );
            put(format!("attentions.{i}.{proj}.bias"), &[HIDDEN], 0.);
        }
        for layer_norm in ["layer_norm1", "layer_norm2"] {
            put(format!("{layer_norm}.{i}.weight"), &[HIDDEN], 1.);
            put(format!("{layer_norm}.{i}.bias"), &[HIDDEN], 0.);
        }
        put(format!("ffns.{i}.lin1.weight"), &[FFN, HIDDEN], 0.);
        put(format!("ffns.{i}.lin1.bias"), &[FFN], 0.);
        put(format!("ffns.{i}.lin2.weight"), &[HIDDEN, FFN], 0.);
        put(format!("ffns.{i}.lin2.bias"), &[HIDDEN], 0.);
    }
    weights
}

fn reference(
    weights: &Weights,
    ids: &[i64],
    positions: &[i64],
    types: Option<&[i64]>,
    mask: &[i64],
    activation: impl Fn(f32) -> f32,
) -> Vec<f32> {
    let row = |table: &str, index: i64| {
        let start = index as usize * HIDDEN;
        &weights[table].values[start..start + HIDDEN]
    };
    let mul = |mut x: Vec<f32>, scalar: i64| {
        for value in &mut x {
            *value *= scalar as f32;
        }
        x
    };
    let mut x: Vec<_> = (0..ids.len())
        .map(|i| {
            let mut x = add(
                row("embeddings.weight", ids[i]),
                row("position_embeddings.weight", positions[i]),
            );
            if let Some(types) = types {
                x = add(&x, row("embeddings.weight", types[i]));
            }
            mul(norm(weights, "layer_norm_emb", &x, EPSILON), mask[i])
        })
        .collect();
    let head_width = HIDDEN / HEADS;
    for i in 0..LAYERS {
        let project = |role| {
            let name = format!("attentions.{i}.{role}");
            x.iter()
                .map(|x| linear(weights, &name, x))
                .collect::<Vec<_>>()
        };
        let q = project("q_lin");
        let k = project("k_lin");
        let v = project("v_lin");
        x = x
            .iter()
            .enumerate()
            .map(|(query_index, x)| {
                let mut context = vec![0.0; HIDDEN];
                for h in 0..HEADS {
                    let columns = h * head_width..(h + 1) * head_width;
                    let scores: Vec<_> = k
                        .iter()
                        .zip(mask)
                        .map(|(key, &mask)| {
                            if mask == 0 {
                                f32::MIN
                            } else {
                                columns
                                    .clone()
                                    .map(|c| {
                                        (q[query_index][c] / (head_width as f32).sqrt()) * key[c]
                                    })
                                    .sum::<f32>()
                            }
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exp: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
                    let sum: f32 = exp.iter().sum();
                    for c in columns {
                        context[c] = exp.iter().zip(&v).map(|(p, v)| (p / sum) * v[c]).sum();
                    }
                }
                let projected = linear(weights, &format!("attentions.{i}.out_lin"), &context);
                let x = norm(
                    weights,
                    &format!("layer_norm1.{i}"),
                    &add(x, &projected),
                    EPSILON,
                );
                let mut up = linear(weights, &format!("ffns.{i}.lin1"), &x);
                for value in &mut up {
                    *value = activation(*value);
                }
                let down = linear(weights, &format!("ffns.{i}.lin2"), &up);
                mul(
                    norm(
                        weights,
                        &format!("layer_norm2.{i}"),
                        &add(&x, &down),
                        EPSILON,
                    ),
                    mask[query_index],
                )
            })
            .collect();
    }
    x.into_iter().flatten().collect()
}

fn check_native(
    imported: &ImportedEncoderCheckpoint,
    ids: &[i64],
    extra: &[(&str, &[i64])],
    expected: &[f32],
) {
    let graph = &imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(graph.nodes().values().all(|node| node.is_default_domain()));
    assert_eq!(graph.inputs().len(), extra.len() + 1);
    assert_eq!(imported.model.output_name, "hidden_states");
    let shape = [1, ids.len()];
    let feeds = std::iter::once(("input_ids", ids))
        .chain(extra.iter().copied())
        .map(|(name, ids)| (name, Tensor::from_i64(&shape, ids).unwrap()))
        .collect::<Vec<_>>();
    let feeds = feeds
        .iter()
        .map(|(name, input)| (*name, input))
        .collect::<Vec<_>>();
    for optimization in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), imported.weights.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", optimization)
            .build()
            .unwrap_or_else(|e| panic!("{e:#}"));
        let outputs = session.run(&feeds).unwrap();
        let [output] = outputs.as_slice() else {
            panic!("expected exactly one final hidden state");
        };
        assert_eq!(output.shape, [1, ids.len(), HIDDEN]);
        let actual = output.to_vec_f32();
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() < 5e-4,
                "{optimization} hidden state [{i}]: Native={a}, scalar={b}"
            );
        }
    }
}

fn import(root: &Path, ports: XlmFeaturePorts) -> ImportedEncoderCheckpoint {
    import_xlm_feature_checkpoint(root, Arc::new(Admission), ImportOptions::default(), ports)
        .unwrap_or_else(|e| panic!("{e:#}"))
}

#[test]
fn xlm_default_mask_uses_non_padding_count_as_prefix_and_attends_bidirectionally() {
    let root = tempfile::tempdir_in(".").unwrap();
    let weights = fixture();
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config("XLMModel"),
        |n| Some(n.into()),
        &[],
    );
    let model = import(root.path(), XlmFeaturePorts::default());
    // The interior pad is visible; the last non-pad token is outside the inferred prefix.
    let prefix = [1, 1, 1, 0];
    let expected = reference(&weights, &IDS, &ORDER, None, &prefix, gelu_exact);
    check_native(&model, &IDS, &[], &expected);

    let changed = [IDS[0], IDS[1], 0, IDS[3]];
    let changed_expected = reference(&weights, &changed, &ORDER, None, &prefix, gelu_exact);
    assert!(
        expected[..HIDDEN]
            .iter()
            .zip(&changed_expected)
            .any(|(a, b)| (a - b).abs() > 0.01),
        "the fixture must expose future-token influence at the first token"
    );
    check_native(&model, &changed, &[], &changed_expected);
}

#[test]
fn xlm_explicit_ports_preserve_shared_token_embedding_and_original_byte_ranges() {
    let root = tempfile::tempdir_in(".").unwrap();
    let weights = fixture();
    let mut cfg = config("XLMWithLMHeadModel");
    cfg["gelu_activation"] = json!(false);
    let canonical_positions: Vec<_> = (0..POSITIONS as i64).collect();
    write_mapped_checkpoint_with_positions(
        root.path(),
        &weights,
        &cfg,
        |name| Some(format!("transformer.{name}")),
        &[("pred_layer.proj.bias", &[VOCAB], &[0.; VOCAB])],
        Some(("transformer.position_ids", &canonical_positions)),
    );
    let file = fs::read(root.path().join("model.safetensors")).unwrap();
    let header_size = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&file[8..8 + header_size]).unwrap();
    let model = import(
        root.path(),
        XlmFeaturePorts {
            attention_mask: true,
            token_type_ids: true,
            position_ids: true,
        },
    );
    assert_eq!(model.model.source_bindings.len(), weights.len());
    for (name, tensor) in &weights {
        let key = format!("transformer.{name}");
        let weight = model.weights.named_initializer(&key).unwrap();
        assert_eq!(weight.weight().dtype(), DataType::Float32);
        assert_eq!(weight.weight().dims(), tensor.shape);
        let (_, offset, len) = model
            .weights
            .external_mmap_provenance(weight.weight())
            .unwrap();
        let start = header[&key]["data_offsets"][0].as_u64().unwrap() as usize;
        let end = header[&key]["data_offsets"][1].as_u64().unwrap() as usize;
        assert_eq!((offset, len), (8 + header_size + start, end - start));
        assert_eq!(
            model.weights.bytes(weight.weight()).unwrap(),
            &file[offset..offset + len]
        );
    }
    assert!(
        model
            .weights
            .named_initializer("pred_layer.proj.bias")
            .is_none()
    );
    assert!(
        model
            .weights
            .named_initializer("transformer.position_ids")
            .is_none()
    );

    let types = [4, 1, 2, 3];
    let positions = [4, 0, 3, 1];
    // Values other than one are visible and also scale the rows at each block boundary.
    for mask in [[2, 0, -1, 1], [0, 0, 0, 0]] {
        let expected = reference(&weights, &IDS, &positions, Some(&types), &mask, |x| {
            x.max(0.)
        });
        check_native(
            &model,
            &IDS,
            &[
                ("attention_mask", &mask),
                ("token_type_ids", &types),
                ("position_ids", &positions),
            ],
            &expected,
        );
    }
}

#[test]
fn xlm_rejects_unsupported_source_profiles_and_unrecognized_parameter_roles() {
    let error = |key: &str, value: Value| {
        let root = tempfile::tempdir_in(".").unwrap();
        let mut cfg = config("XLMModel");
        cfg[key] = value;
        fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
        let error = import_xlm_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            XlmFeaturePorts::default(),
        )
        .err()
        .expect("invalid config must be rejected before SafeTensors admission");
        format!("{error:#}")
    };
    for (key, value, message) in [
        ("causal", json!(true), "causal=false"),
        ("n_langs", json!(2), "n_langs=2"),
        (
            "sinusoidal_embeddings",
            json!(true),
            "sinusoidal_embeddings=false",
        ),
        (
            "pad_token_id",
            json!(1),
            "pad_token_id and legacy pad_index disagree",
        ),
        (
            "torch_dtype",
            json!("float16"),
            "explicitly declared float32 only",
        ),
    ] {
        assert!(error(key, value).contains(message));
    }

    let root = tempfile::tempdir_in(".").unwrap();
    write_mapped_checkpoint(
        root.path(),
        &fixture(),
        &config("XLMModel"),
        |n| Some(n.into()),
        &[("lang_embeddings.weight", &[1, HIDDEN], &[0.; HIDDEN])],
    );
    let error = import_xlm_feature_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        XlmFeaturePorts::default(),
    )
    .err()
    .expect("unexpected language table must not be silently dropped");
    assert!(format!("{error:#}").contains("unsupported XLM tensor \"lang_embeddings.weight\""));
}
