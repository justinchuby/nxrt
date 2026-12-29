use super::{
    Admission, SourceTensor, Weights, add, gelu_exact, linear, norm, write_mapped_checkpoint,
};
use nxrt_ir::DataType;
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_encoder_checkpoint};
use serde_json::{Value, json};
use std::sync::Arc;

const EMBED: usize = 4;
const HIDDEN: usize = 8;
const INTERMEDIATE: usize = 11;
const HEADS: usize = 2;
const WIDTH: usize = 2;
const PROJECTED: usize = HEADS * WIDTH;
const KERNEL: usize = 5;
const VOCAB: usize = 7;
const POSITIONS: usize = 12;
const LAYERS: usize = 2;
const EPSILON: f32 = 1e-5;
const WORDS: &str = "embeddings.word_embeddings.weight";

fn config() -> Value {
    json!({
        "model_type":"convbert", "architectures":["ConvBertModel"], "dtype":"float32",
        "embedding_size":EMBED, "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE,
        "num_hidden_layers":LAYERS, "num_attention_heads":HEADS * 2, "head_ratio":2,
        "conv_kernel_size":KERNEL, "num_groups":1, "vocab_size":VOCAB,
        "max_position_embeddings":POSITIONS, "type_vocab_size":2, "pad_token_id":0,
        "hidden_act":"gelu", "layer_norm_eps":EPSILON,
    })
}

fn fixture() -> Weights {
    let mut weights = Weights::new();
    let mut seed = 0x7d35_8debu32;
    let mut put = |name: String, shape: &[usize]| {
        let center = if name.ends_with("LayerNorm.weight") {
            1.
        } else {
            0.
        };
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                center + (f32::from((seed >> 24) as u8) - 128.) / 384.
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
    put(WORDS.into(), &[VOCAB, EMBED]);
    put(
        "embeddings.position_embeddings.weight".into(),
        &[POSITIONS, EMBED],
    );
    put(
        "embeddings.token_type_embeddings.weight".into(),
        &[2, EMBED],
    );
    for (suffix, shape) in [
        ("embeddings.LayerNorm.weight", &[EMBED][..]),
        ("embeddings.LayerNorm.bias", &[EMBED][..]),
        ("embeddings_project.weight", &[HIDDEN, EMBED][..]),
        ("embeddings_project.bias", &[HIDDEN][..]),
    ] {
        put(suffix.into(), shape);
    }
    for i in 0..LAYERS {
        for (role, n, m) in [
            ("attention.self.query", PROJECTED, HIDDEN),
            ("attention.self.key", PROJECTED, HIDDEN),
            ("attention.self.value", PROJECTED, HIDDEN),
            (
                "attention.self.conv_kernel_layer",
                HEADS * KERNEL,
                PROJECTED,
            ),
            ("attention.self.conv_out_layer", PROJECTED, HIDDEN),
            ("attention.output.dense", HIDDEN, HIDDEN),
            ("intermediate.dense", INTERMEDIATE, HIDDEN),
            ("output.dense", HIDDEN, INTERMEDIATE),
        ] {
            put(format!("encoder.layer.{i}.{role}.weight"), &[n, m]);
            put(format!("encoder.layer.{i}.{role}.bias"), &[n]);
        }
        for block in ["attention.output.LayerNorm", "output.LayerNorm"] {
            put(format!("encoder.layer.{i}.{block}.weight"), &[HIDDEN]);
            put(format!("encoder.layer.{i}.{block}.bias"), &[HIDDEN]);
        }
        for (key, shape) in [
            ("depthwise.weight", &[HIDDEN, 1, KERNEL][..]),
            ("pointwise.weight", &[PROJECTED, HIDDEN, 1][..]),
            ("bias", &[PROJECTED, 1][..]),
        ] {
            put(
                format!("encoder.layer.{i}.attention.self.key_conv_attn_layer.{key}"),
                shape,
            );
        }
    }
    weights
}

fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<_> = values.iter().map(|x| (x - max).exp()).collect();
    let sum = exp.iter().sum::<f32>();
    exp.iter().map(|x| x / sum).collect()
}

fn reference(
    weights: &Weights,
    ids: &[i64],
    types: &[i64],
    keep: &[i64],
    drop_convolution: bool,
) -> Vec<f32> {
    let embedding = |table: &str, row| &weights[table].values[row * EMBED..(row + 1) * EMBED];
    let mut rows: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let word = embedding(WORDS, id as usize);
            let token_type =
                embedding("embeddings.token_type_embeddings.weight", types[i] as usize);
            let position = embedding("embeddings.position_embeddings.weight", i);
            let x = norm(
                weights,
                "embeddings.LayerNorm",
                &add(&add(word, position), token_type),
                EPSILON,
            );
            linear(weights, "embeddings_project", &x)
        })
        .collect();
    for i in 0..LAYERS {
        let path = |role: &str| format!("encoder.layer.{i}.{role}");
        let project_all = |role| {
            let stem = path(role);
            rows.iter()
                .map(|x| linear(weights, &stem, x))
                .collect::<Vec<_>>()
        };
        let queries = project_all("attention.self.query");
        let keys = project_all("attention.self.key");
        let values = project_all("attention.self.value");
        let local = project_all("attention.self.conv_out_layer");
        let depth = &weights[&path("attention.self.key_conv_attn_layer.depthwise.weight")].values;
        let point = &weights[&path("attention.self.key_conv_attn_layer.pointwise.weight")].values;
        let bias = &weights[&path("attention.self.key_conv_attn_layer.bias")].values;
        let neighbor =
            |p: usize, tap: usize| (p + tap).checked_sub(KERNEL / 2).filter(|&j| j < ids.len());
        rows = (0..ids.len())
            .map(|p| {
                let depthwise: Vec<_> = (0..HIDDEN)
                    .map(|c| {
                        (0..KERNEL)
                            .filter_map(|t| {
                                neighbor(p, t).map(|j| depth[c * KERNEL + t] * rows[j][c])
                            })
                            .sum::<f32>()
                    })
                    .collect();
                let gated: Vec<_> = (0..PROJECTED)
                    .map(|c| {
                        let key = point[c * HIDDEN..(c + 1) * HIDDEN]
                            .iter()
                            .zip(&depthwise)
                            .map(|(w, x)| w * x)
                            .sum::<f32>()
                            + bias[c];
                        key * queries[p][c]
                    })
                    .collect();
                let kernel_logits =
                    linear(weights, &path("attention.self.conv_kernel_layer"), &gated);
                let mut mixed = vec![0.; HIDDEN];
                for h in 0..HEADS {
                    let start = h * WIDTH;
                    let logits: Vec<_> = keys
                        .iter()
                        .zip(keep)
                        .map(|(key, &mask)| {
                            if mask == 0 {
                                f32::MIN
                            } else {
                                (start..start + WIDTH)
                                    .map(|c| queries[p][c] * key[c])
                                    .sum::<f32>()
                                    / (WIDTH as f32).sqrt()
                            }
                        })
                        .collect();
                    let attention = softmax(&logits);
                    let kernel = softmax(&kernel_logits[h * KERNEL..(h + 1) * KERNEL]);
                    for c in start..start + WIDTH {
                        mixed[c] = values.iter().zip(&attention).map(|(v, a)| v[c] * a).sum();
                        if !drop_convolution {
                            mixed[PROJECTED + c] = kernel
                                .iter()
                                .enumerate()
                                .filter_map(|(t, a)| neighbor(p, t).map(|j| a * local[j][c]))
                                .sum();
                        }
                    }
                }
                let mixed = linear(weights, &path("attention.output.dense"), &mixed);
                let x = norm(
                    weights,
                    &path("attention.output.LayerNorm"),
                    &add(&rows[p], &mixed),
                    EPSILON,
                );
                let up: Vec<_> = linear(weights, &path("intermediate.dense"), &x)
                    .into_iter()
                    .map(gelu_exact)
                    .collect();
                let down = linear(weights, &path("output.dense"), &up);
                norm(weights, &path("output.LayerNorm"), &add(&x, &down), EPSILON)
            })
            .collect();
    }
    rows.into_iter().flatten().collect()
}

#[test]
fn convbert_mixed_encoder_matches_scalar_at_padding_and_window_edges() {
    let w = fixture();
    let root = tempfile::tempdir().unwrap();
    let source_key = |name: &str| format!("convbert.{name}");
    write_mapped_checkpoint(
        root.path(),
        &w,
        &config(),
        |name| Some(source_key(name)),
        &[],
    );
    let imported =
        import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    let graph = &imported.model.graph;
    super::quality::assert_clean(graph);
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Attention")
            .count(),
        LAYERS
    );
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(graph.nodes().values().all(|n| n.is_default_domain()));
    assert_eq!(imported.model.output_name, "hidden_states");
    let source = std::fs::read(root.path().join("model.safetensors")).unwrap();
    let header_len = u64::from_le_bytes(source[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&source[8..8 + header_len]).unwrap();
    for (role, data) in &w {
        let name = source_key(role);
        let bound = imported.weights.named_initializer(&name).unwrap();
        let weight = bound.weight();
        let (_, offset, len) = imported.weights.external_mmap_provenance(weight).unwrap();
        let range = header[&name]["data_offsets"].as_array().unwrap();
        let begin = range[0].as_u64().unwrap() as usize;
        let end = range[1].as_u64().unwrap() as usize;
        assert_eq!(weight.dtype(), DataType::Float32);
        assert_eq!(weight.dims(), data.shape);
        assert_eq!((offset, len), (8 + header_len + begin, end - begin));
        assert_eq!(
            imported.weights.bytes(weight).unwrap(),
            &source[offset..offset + len]
        );
    }
    for optimization in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(graph.clone(), imported.weights.clone())
            .execution_provider(crate::cpu_for_test(optimization))
            .build()
            .unwrap();
        for (ids, types, mask) in [
            (&[2, 0, 4][..], &[0, 1, 0][..], &[1, 0, 1][..]),
            (
                &[1, 5, 0, 3, 4, 6][..],
                &[1, 1, 0, 0, 0, 1][..],
                &[1, 1, 0, 1, 0, 1][..],
            ),
            (&[3, 1][..], &[0, 1][..], &[0, 0][..]),
            (&[4][..], &[1][..], &[1][..]),
        ] {
            let expected = reference(&w, ids, types, mask, false);
            if ids.len() > KERNEL {
                let without_convolution = reference(&w, ids, types, mask, true);
                assert!(
                    expected
                        .iter()
                        .zip(without_convolution)
                        .any(|(a, b)| (a - b).abs() > 0.01)
                );
            }
            let shape = [1, ids.len()];
            let ids = Tensor::from_i64(&shape, ids).unwrap();
            let segments = Tensor::from_i64(&shape, types).unwrap();
            let attention = Tensor::from_i64(&shape, mask).unwrap();
            let values = session
                .run(&[
                    ("input_ids", &ids),
                    ("attention_mask", &attention),
                    ("token_type_ids", &segments),
                ])
                .unwrap();
            assert_eq!(values.len(), 1);
            assert_eq!(values[0].shape, [1, shape[1], HIDDEN]);
            let actual = values[0].to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (a - b).abs() < 7e-4,
                    "{optimization} seq={} value[{i}]: Native={a} scalar={b}",
                    shape[1]
                );
            }
        }
    }
}

#[test]
fn convbert_rejects_noncanonical_profiles_before_opening_weights() {
    let root = tempfile::tempdir().unwrap();
    for (field, value) in [
        ("architectures", json!(["ConvBertForMaskedLM"])),
        ("num_groups", json!(2)),
        ("head_ratio", json!(1)),
        ("conv_kernel_size", json!(4)),
        ("add_cross_attention", json!(true)),
        ("dtype", json!("float16")),
    ] {
        let mut cfg = config();
        cfg[field] = value;
        std::fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
        let err =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .err()
                .expect("unsupported ConvBERT profile");
        assert!(format!("{err:#}").contains(field), "{field}: {err:#}");
    }
}

#[test]
fn convbert_rejects_relaid_convolution_bias_even_with_the_same_byte_count() {
    let mut weights = fixture();
    let key = "encoder.layer.0.attention.self.key_conv_attn_layer.bias";
    weights.get_mut(key).unwrap().shape = vec![PROJECTED];
    let root = tempfile::tempdir().unwrap();
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config(),
        |name| Some(name.into()),
        &[],
    );
    let err = import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        .err()
        .expect("convolution bias must keep shape [projected, 1]");
    assert!(format!("{err:#}").contains(key), "{err:#}");
}
