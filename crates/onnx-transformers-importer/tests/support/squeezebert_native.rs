use super::{
    Admission, HEADS, HIDDEN, LAYERS, POSITIONS, SourceTensor, VOCAB, Weights, add, norm, weights,
    write_mapped_checkpoint,
};
use nxrt_ir::{Attribute, DataType};
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_masked_lm_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, sync::Arc};

const FF: usize = 8;
const EMBED_EPS: f32 = 0.125;
const WORDS: &str = "embeddings.word_embeddings.weight";
const POS: &str = "embeddings.position_embeddings.weight";
const TYPES: &str = "embeddings.token_type_embeddings.weight";
const CONVS: [(&str, usize, usize, usize); 6] = [
    ("attention.query", 2, HIDDEN, HIDDEN),
    ("attention.key", 1, HIDDEN, HIDDEN),
    ("attention.value", 4, HIDDEN, HIDDEN),
    ("post_attention.conv1d", 2, HIDDEN, HIDDEN),
    ("intermediate.conv1d", 4, HIDDEN, FF),
    ("output.conv1d", 2, FF, HIDDEN),
];

fn config() -> Value {
    json!({
        "model_type":"squeezebert", "architectures":["SqueezeBertModel"], "dtype":"float32",
        "hidden_size":HIDDEN, "embedding_size":HIDDEN, "intermediate_size":FF,
        "num_hidden_layers":LAYERS, "num_attention_heads":HEADS, "vocab_size":VOCAB,
        "max_position_embeddings":POSITIONS, "type_vocab_size":2, "pad_token_id":3,
        "q_groups":2, "k_groups":1, "v_groups":4, "post_attention_groups":2,
        "intermediate_groups":4, "output_groups":2, "layer_norm_eps":EMBED_EPS
    })
}

fn fixture() -> Weights {
    let mut w = weights();
    w.retain(|name, _| name.starts_with("embeddings."));
    // At token 2 in position zero, the order of the two embedding adds is observable.
    w.get_mut(WORDS).unwrap().values[2 * HIDDEN] = 33_554_432.;
    w.get_mut(POS).unwrap().values[0] = -33_554_432.;
    w.get_mut(TYPES).unwrap().values[HIDDEN] = 0.75;
    let mut seed = 41_u32;
    let mut put = |name, shape: &[usize], offset| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 16) as f32 * (1.4 / 65535.) - 0.7) + offset
            })
            .collect();
        w.insert(
            name,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    for layer in 0..LAYERS {
        for (role, groups, input, output) in CONVS {
            put(
                format!("encoder.layers.{layer}.{role}.weight"),
                &[output, input / groups, 1],
                0.,
            );
            put(format!("encoder.layers.{layer}.{role}.bias"), &[output], 0.);
        }
        for role in ["post_attention.layernorm", "output.layernorm"] {
            put(
                format!("encoder.layers.{layer}.{role}.weight"),
                &[HIDDEN],
                1.,
            );
            put(format!("encoder.layers.{layer}.{role}.bias"), &[HIDDEN], 0.);
        }
    }
    w
}

fn pointwise(w: &Weights, layer: usize, projection: usize, row: &[f32]) -> Vec<f32> {
    let (role, groups, input, output) = CONVS[projection];
    let stem = format!("encoder.layers.{layer}.{role}");
    let in_per_group = input / groups;
    let out_per_group = output / groups;
    let weights = &w[&format!("{stem}.weight")].values;
    let bias = &w[&format!("{stem}.bias")].values;
    (0..output)
        .map(|channel| {
            let source = channel / out_per_group * in_per_group;
            let kernel = channel * in_per_group;
            weights[kernel..kernel + in_per_group]
                .iter()
                .zip(&row[source..source + in_per_group])
                .map(|(a, b)| a * b)
                .sum::<f32>()
                + bias[channel]
        })
        .collect()
}

fn gelu(x: f32) -> f32 {
    // Integrate the normal density independently of the runtime's Erf implementation.
    let a = f64::from(x);
    let step = a / 128.;
    let density = |t: f64| (-0.5 * t * t).exp();
    let sum = (1..128)
        .map(|i| (if i % 2 == 0 { 2. } else { 4. }) * density(f64::from(i) * step))
        .sum::<f64>();
    let cdf = 0.5 + step / 3. * (1. + density(a) + sum) / (2. * std::f64::consts::PI).sqrt();
    (a * cdf) as f32
}

fn reference(w: &Weights, ids: &[i64], types: &[i64], mask: &[i64]) -> Vec<f32> {
    let row = |table: &str, index: usize| &w[table].values[index * HIDDEN..(index + 1) * HIDDEN];
    let mut x: Vec<_> = ids
        .iter()
        .zip(types)
        .enumerate()
        .map(|(position, (&id, &segment))| {
            let sum = add(
                &add(row(WORDS, id as usize), row(POS, position)),
                row(TYPES, segment as usize),
            );
            norm(w, "embeddings.LayerNorm", &sum, EMBED_EPS)
        })
        .collect();
    let head_width = HIDDEN / HEADS;
    for layer in 0..LAYERS {
        let project = |role| {
            x.iter()
                .map(|token| pointwise(w, layer, role, token))
                .collect::<Vec<_>>()
        };
        let [queries, keys, values] = [project(0), project(1), project(2)];
        for (token, query) in x.iter_mut().zip(&queries) {
            let mut context = vec![0.; HIDDEN];
            for h in 0..HEADS {
                let begin = h * head_width;
                let end = begin + head_width;
                let scores: Vec<_> = keys
                    .iter()
                    .zip(mask)
                    .map(|(key, &keep)| {
                        let dot = query[begin..end]
                            .iter()
                            .zip(&key[begin..end])
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                        dot / (head_width as f32).sqrt() + if keep != 0 { 0. } else { f32::MIN }
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp: Vec<_> = scores.iter().map(|score| (score - max).exp()).collect();
                let sum: f32 = exp.iter().sum();
                for j in begin..end {
                    context[j] = exp
                        .iter()
                        .zip(&values)
                        .map(|(&p, value)| p / sum * value[j])
                        .sum();
                }
            }
            let attention = pointwise(w, layer, 3, &context);
            let post = norm(
                w,
                &format!("encoder.layers.{layer}.post_attention.layernorm"),
                &add(token, &attention),
                1e-12,
            );
            let up: Vec<_> = pointwise(w, layer, 4, &post)
                .into_iter()
                .map(gelu)
                .collect();
            let down = pointwise(w, layer, 5, &up);
            *token = norm(
                w,
                &format!("encoder.layers.{layer}.output.layernorm"),
                &add(&post, &down),
                1e-12,
            );
        }
    }
    x.into_iter().flatten().collect()
}

#[test]
fn squeezebert_native_preserves_grouped_convs_embedding_order_and_key_mask() {
    let w = fixture();
    for prefix in ["", "transformer."] {
        let root = tempfile::tempdir().unwrap();
        let pooler_weight = format!("{prefix}pooler.dense.weight");
        let pooler_bias = format!("{prefix}pooler.dense.bias");
        write_mapped_checkpoint(
            root.path(),
            &w,
            &config(),
            |name| Some(format!("{prefix}{name}")),
            &[
                (&pooler_weight, &[HIDDEN, HIDDEN], &[0.; HIDDEN * HIDDEN]),
                (&pooler_bias, &[HIDDEN], &[0.; HIDDEN]),
            ],
        );
        let model =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        let graph = &model.model.graph;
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
        assert!(graph.nodes().values().all(|node| node.is_default_domain()));
        let mut groups: Vec<_> = graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Conv")
            .map(|node| node.attr("group").and_then(Attribute::as_int).unwrap())
            .collect();
        groups.sort_unstable();
        let mut original: Vec<_> = (0..LAYERS)
            .flat_map(|_| CONVS.map(|(_, groups, _, _)| groups as i64))
            .collect();
        original.sort_unstable();
        assert_eq!(groups, original);
        assert!(model.weights.named_initializer(&pooler_weight).is_none());

        let checkpoint = fs::read(root.path().join("model.safetensors")).unwrap();
        let data_start = 8 + u64::from_le_bytes(checkpoint[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&checkpoint[8..data_start]).unwrap();
        for (role, data) in &w {
            let name = format!("{prefix}{role}");
            let initializer = model.weights.named_initializer(&name).unwrap();
            let weight = initializer.weight();
            let index = &header[&name]["data_offsets"];
            let start = index[0].as_u64().unwrap() as usize;
            let end = index[1].as_u64().unwrap() as usize;
            let (_, offset, length) = model.weights.external_mmap_provenance(weight).unwrap();
            assert_eq!(
                (offset, length),
                (data_start + start, end - start),
                "{name}"
            );
            assert_eq!(weight.dtype(), DataType::Float32, "{name}");
            assert_eq!(weight.dims(), data.shape, "{name}");
            assert_eq!(
                model.weights.bytes(weight).unwrap(),
                &checkpoint[data_start + start..data_start + end],
                "{name}"
            );
        }

        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), model.weights.clone())
                .execution_provider(crate::cpu_for_test(optimization))
                .build()
                .unwrap();
            assert!(session.inputs().iter().map(|p| p.name.as_str()).eq([
                "input_ids",
                "attention_mask",
                "token_type_ids"
            ]));
            assert_eq!(session.outputs()[0].name, "hidden_states");
            for (ids, segments, mask) in [
                (&[2, 4, 3][..], &[1, 0, 1][..], &[1, 0, -2][..]),
                (&[2, 3, 1, 4, 0][..], &[1, 0, 1, 0, 1][..], &[0; 5][..]),
            ] {
                let expected = reference(&w, ids, segments, mask);
                let shape = [1, ids.len()];
                let tokens = Tensor::from_i64(&shape, ids).unwrap();
                let types = Tensor::from_i64(&shape, segments).unwrap();
                let mask = Tensor::from_i64(&shape, mask).unwrap();
                let result = session
                    .run(&[
                        ("input_ids", &tokens),
                        ("attention_mask", &mask),
                        ("token_type_ids", &types),
                    ])
                    .unwrap();
                assert_eq!(result.len(), 1);
                assert_eq!(result[0].shape, [1, ids.len(), HIDDEN]);
                let actual = result[0].to_vec_f32();
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, b)) in actual.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{optimization} seq={} value[{i}]: Native={a} scalar={b}",
                        ids.len()
                    );
                }
            }
        }
    }
}

#[test]
fn squeezebert_rejects_unrepresentable_profiles_and_non_original_conv_geometry() {
    let root = tempfile::tempdir().unwrap();
    for (field, value, message) in [
        (
            "embedding_size",
            json!(HIDDEN + 1),
            "must equal hidden_size",
        ),
        ("k_groups", json!(0), "k_groups=0 must be positive"),
        ("intermediate_groups", json!(3), "intermediate_groups=3"),
        (
            "dtype",
            json!("float16"),
            "explicitly declared original float32",
        ),
        (
            "output_attentions",
            json!(true),
            "returns last_hidden_state only",
        ),
        (
            "architectures",
            json!(["SqueezeBertForMaskedLM"]),
            "not task heads",
        ),
    ] {
        let mut cfg = config();
        cfg[field] = value;
        fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
        let err =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .err()
                .expect("reject invalid config before opening weights");
        assert!(format!("{err:#}").contains(message), "{err:#}");
    }
    fs::write(root.path().join("config.json"), config().to_string()).unwrap();
    let err =
        import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("do not route SqueezeBertModel to the masked-language task");
    assert!(format!("{err:#}").contains("not task heads"), "{err:#}");

    let mut w = fixture();
    let key = "encoder.layers.0.attention.query.weight";
    w.get_mut(key).unwrap().shape.pop();
    write_mapped_checkpoint(
        root.path(),
        &w,
        &config(),
        |name| Some(name.to_owned()),
        &[],
    );
    let err = import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        .err()
        .expect("do not reinterpret a flattened group weight as Conv1d");
    assert!(format!("{err:#}").contains(key), "{err:#}");
    assert!(format!("{err:#}").contains("[4, 2, 1]"), "{err:#}");
}
