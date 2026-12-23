use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, VOCAB, Weights, add,
    gelu_exact, linear, norm, weights, write_mapped_checkpoint,
};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_masked_lm_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, sync::Arc};

const PAD_ID: usize = 1;
const WINDOWS: [usize; LAYERS] = [2, 4];

fn config() -> Value {
    json!({
        "model_type":"longformer", "architectures":["LongformerModel"],
        "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE,
        "num_hidden_layers":LAYERS, "num_attention_heads":HEADS,
        "attention_window":WINDOWS, "vocab_size":VOCAB, "max_position_embeddings":POSITIONS,
        "type_vocab_size":2, "pad_token_id":PAD_ID, "layer_norm_eps":EPSILON,
        "dtype":"float32"
    })
}

fn reference(weights: &Weights, ids: &[i64], types: &[i64], mask: &[i64]) -> Vec<f32> {
    let embedding = |table: &str, id: usize| &weights[table].values[id * HIDDEN..(id + 1) * HIDDEN];
    let mut position = PAD_ID;
    let mut x: Vec<_> = ids
        .iter()
        .zip(types)
        .map(|(&id, &segment)| {
            let id = id as usize;
            let position_id = if id == PAD_ID {
                PAD_ID
            } else {
                position += 1;
                position
            };
            let word = embedding("embeddings.word_embeddings.weight", id);
            let pos = embedding("embeddings.position_embeddings.weight", position_id);
            let seg = embedding("embeddings.token_type_embeddings.weight", segment as usize);
            norm(
                weights,
                "embeddings.LayerNorm",
                &add(&add(word, pos), seg),
                EPSILON,
            )
        })
        .collect();
    for (layer, window) in WINDOWS.into_iter().enumerate() {
        let name = |role: &str| format!("encoder.layer.{layer}.{role}");
        let project = |role| {
            x.iter()
                .map(|row| linear(weights, &name(role), row))
                .collect::<Vec<_>>()
        };
        let q = project("attention.self.query");
        let k = project("attention.self.key");
        let v = project("attention.self.value");
        let head_width = HIDDEN / HEADS;
        x = x
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut context = [0.; HIDDEN];
                if mask[i] == 1 {
                    for head in 0..HEADS {
                        let start = head * head_width;
                        let lanes = start..start + head_width;
                        let scores: Vec<_> = (0..ids.len())
                            .filter(|&j| i.abs_diff(j) <= window / 2 && mask[j] == 1)
                            .map(|j| {
                                let score = lanes
                                    .clone()
                                    .map(|d| (q[i][d] / (head_width as f32).sqrt()) * k[j][d])
                                    .sum::<f32>();
                                (j, score)
                            })
                            .collect();
                        let max = scores
                            .iter()
                            .map(|&(_, value)| value)
                            .fold(f32::NEG_INFINITY, f32::max);
                        let denom = scores.iter().map(|&(_, s)| (s - max).exp()).sum::<f32>();
                        for (j, s) in scores {
                            let p = (s - max).exp() / denom;
                            for d in lanes.clone() {
                                context[d] += p * v[j][d];
                            }
                        }
                    }
                }
                let h = linear(weights, &name("attention.output.dense"), &context);
                let h = norm(
                    weights,
                    &name("attention.output.LayerNorm"),
                    &add(row, &h),
                    EPSILON,
                );
                let mut ff = linear(weights, &name("intermediate.dense"), &h);
                ff.iter_mut().for_each(|f| *f = gelu_exact(*f));
                let ff = linear(weights, &name("output.dense"), &ff);
                norm(weights, &name("output.LayerNorm"), &add(&h, &ff), EPSILON)
            })
            .collect();
    }
    x.into_iter().flatten().collect()
}

#[test]
fn longformer_native_features_match_scalar_window_and_preserve_original_ranges() {
    let weights = weights();
    let mut global = Weights::new();
    for layer in 0..LAYERS {
        for projection in ["query", "key", "value"] {
            for kind in ["weight", "bias"] {
                let local = format!("encoder.layer.{layer}.attention.self.{projection}.{kind}");
                let name =
                    format!("encoder.layer.{layer}.attention.self.{projection}_global.{kind}");
                let original = &weights[&local];
                global.insert(
                    name,
                    super::SourceTensor {
                        shape: original.shape.clone(),
                        values: original.values.iter().map(|x| 5. - x).collect(),
                    },
                );
            }
        }
    }
    for prefix in ["", "longformer."] {
        let root = tempfile::tempdir().unwrap();
        let extra: Vec<_> = global
            .iter()
            .map(|(name, data)| (format!("{prefix}{name}"), data))
            .collect();
        let extra: Vec<_> = extra
            .iter()
            .map(|(name, data)| (name.as_str(), data.shape.as_slice(), data.values.as_slice()))
            .collect();
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &config(),
            |name| Some(format!("{prefix}{name}")),
            &extra,
        );
        let imported =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        let graph = &imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(graph.nodes().values().all(|n| n.is_default_domain()));
        assert!(
            graph.nodes().values().all(|n| n.op_type != "Attention"),
            "this profile must build block-local attention, not full attention with a dense mask"
        );
        assert_eq!(imported.model.output_name, "hidden_states");
        assert_eq!(imported.model.max_sequence_length, POSITIONS - PAD_ID - 1);
        let bytes = fs::read(root.path().join("model.safetensors")).unwrap();
        let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&bytes[8..start]).unwrap();
        for (role, data) in &weights {
            let name = format!("{prefix}{role}");
            let weight = imported.weights.named_initializer(&name).unwrap();
            assert_eq!(weight.weight().dtype(), DataType::Float32);
            assert_eq!(weight.weight().dims(), data.shape);
            let [from, to] =
                [0, 1].map(|i| start + header[&name]["data_offsets"][i].as_u64().unwrap() as usize);
            let (_, offset, len) = imported
                .weights
                .external_mmap_provenance(weight.weight())
                .unwrap();
            assert_eq!((offset, len), (from, to - from), "{name}");
            assert_eq!(
                imported.weights.bytes(weight.weight()).unwrap(),
                &bytes[from..to]
            );
        }
        for (name, ..) in &extra {
            assert!(imported.weights.named_initializer(name).is_none());
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            assert_eq!(
                session
                    .inputs()
                    .iter()
                    .map(|port| port.name.as_str())
                    .collect::<Vec<_>>(),
                ["input_ids", "attention_mask", "token_type_ids"]
            );
            let mut run = |ids: &[i64], mask: &[i64], types: &[i64]| -> anyhow::Result<_> {
                let shape = [1, ids.len()];
                let ids = Tensor::from_i64(&shape, ids).unwrap();
                let mask = Tensor::from_i64(&shape, mask).unwrap();
                let types = Tensor::from_i64(&shape, types).unwrap();
                session
                    .run(&[
                        ("input_ids", &ids),
                        ("attention_mask", &mask),
                        ("token_type_ids", &types),
                    ])
                    .map(|outputs| {
                        assert_eq!(outputs.len(), 1);
                        assert_eq!(outputs[0].shape, [1, shape[1], HIDDEN]);
                        outputs[0].to_vec_f32()
                    })
                    .map_err(Into::into)
            };
            // Sequence length is not aligned. A pad ID is kept as a key while
            // a non-pad ID is masked; only IDs control learned position counts.
            let ids = [2, 1, 4, 3, 2];
            let types = [0, 1, 1, 0, 1];
            let mask = [1, 1, 0, 1, 1];
            for (ids, mask, types) in [
                (ids.as_slice(), mask.as_slice(), types.as_slice()),
                (&[2, 1], &[0, 0], &[1, 0]),
            ] {
                let expected = reference(&weights, ids, types, mask);
                let actual = run(ids, mask, types).unwrap();
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - b).abs() < 0.00015,
                        "{prefix}{optimization} hidden[{i}]: {a} vs {b}"
                    );
                }
            }
            let base = run(&ids, &mask, &types).unwrap();
            let changed = run(&[2, 1, 4, 3, 4], &mask, &types).unwrap();
            for (a, b) in base[..HIDDEN].iter().zip(&changed[..HIDDEN]) {
                assert!(
                    (a - b).abs() < 0.00015,
                    "outside the two-layer receptive field"
                );
            }
            assert!(run(&ids, &[1, 1, 0, 1, 2], &types).is_err());
            assert!(run(&ids, &[1, 1, 0, 1, -1], &types).is_err());
            assert!(
                run(
                    &[PAD_ID as i64; POSITIONS],
                    &[0; POSITIONS],
                    &[0; POSITIONS],
                )
                .is_err()
            );
        }
    }
}

#[test]
fn longformer_declines_other_topologies_and_non_source_precision() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("config.json");
    for (field, value, reason) in [
        (
            "attention_window",
            json!([4, 6]),
            "must divide the largest window",
        ),
        ("attention_window", json!(3), "positive even"),
        (
            "chunk_size_feed_forward",
            json!(3),
            "must divide the source padding alignment",
        ),
        (
            "architectures",
            json!(["LongformerForMaskedLM"]),
            "exactly LongformerModel",
        ),
        (
            "dtype",
            json!("float16"),
            "require original Float32 tensors",
        ),
        (
            "output_attentions",
            json!(true),
            "without auxiliary attention",
        ),
    ] {
        let mut cfg = config();
        cfg[field] = value;
        fs::write(&path, serde_json::to_vec(&cfg).unwrap()).unwrap();
        let Err(error) =
            import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        else {
            panic!("must reject {field}");
        };
        assert!(format!("{error:#}").contains(reason), "{error:#}");
    }
    fs::write(&path, serde_json::to_vec(&config()).unwrap()).unwrap();
    let Err(error) =
        import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("must reject the masked-language route");
    };
    assert!(format!("{error:#}").contains("only LongformerModel features"));
}
