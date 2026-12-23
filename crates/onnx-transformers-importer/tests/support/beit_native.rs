use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, SourceTensor, Weights, gelu_exact,
    linear, norm, write_mapped_checkpoint,
};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImageFeatureLayout, ImportOptions, import_beit_masked_image_checkpoint,
    import_image_classification_checkpoint, import_image_feature_checkpoint,
};
use serde_json::{Value, json};
use std::{path::Path, sync::Arc};

const IMAGE: usize = 4;
const PATCH: usize = 2;
const CHANNELS: usize = 3;
const TOKENS: usize = 5;
const LABELS: usize = 3;
const TABLE_ROWS: usize = 12;
const EMBEDDING: &str = "beit.embeddings.patch_embeddings.projection";
const CLASS: &str = "beit.embeddings.cls_token";
const POSITIONS: &str = "beit.embeddings.position_embeddings";
const TABLE: &str = "relative_position_bias_table";

// Two-by-two raster, including the three distinct CLS interactions.
const INDICES: [[usize; TOKENS]; TOKENS] = [
    [11, 9, 9, 9, 9],
    [10, 4, 3, 1, 0],
    [10, 5, 4, 2, 1],
    [10, 7, 6, 4, 3],
    [10, 8, 7, 5, 4],
];

#[derive(Clone, Copy, Debug)]
struct Profile {
    legacy: bool,
    mean: bool,
    local: bool,
    shared: bool,
    absolute: bool,
    scales: bool,
    head_dim: usize,
}

const LOCAL: Profile = Profile {
    legacy: true,
    mean: true,
    local: true,
    shared: false,
    absolute: false,
    scales: true,
    head_dim: HIDDEN / HEADS,
};
const SHARED: Profile = Profile {
    legacy: false,
    mean: false,
    local: false,
    shared: true,
    absolute: true,
    scales: false,
    head_dim: 3,
};

impl Profile {
    fn config(self) -> Value {
        let mut cfg = json!({
            "model_type":"beit", "architectures":["BeitForImageClassification"],
            "image_size":IMAGE, "patch_size":PATCH, "num_channels":CHANNELS, "hidden_size":HIDDEN,
            "num_hidden_layers":LAYERS, "num_attention_heads":HEADS, "intermediate_size":INTERMEDIATE,
            "layer_norm_eps":EPSILON, "hidden_act":"gelu", "torch_dtype":"float32", "num_labels":LABELS,
            "use_mean_pooling":self.mean, "use_relative_position_bias":self.local,
            "use_shared_relative_position_bias":self.shared, "use_absolute_position_embeddings":self.absolute,
            "layer_scale_init_value":if self.scales { 0.1 } else { 0.0 },
            "hidden_dropout_prob":0.2, "drop_path_rate":0.3,
        });
        if self.head_dim != HIDDEN / HEADS {
            cfg["head_dim"] = json!(self.head_dim);
            cfg["image_size"] = json!([IMAGE, IMAGE]);
        }
        cfg
    }

    fn stem(self, layer: usize) -> String {
        if self.legacy {
            format!("beit.encoder.layer.{layer}")
        } else {
            format!("beit.layers.{layer}")
        }
    }

    fn projections(self) -> [&'static str; 6] {
        if self.legacy {
            [
                "attention.attention.query",
                "attention.attention.key",
                "attention.attention.value",
                "attention.output.dense",
                "intermediate.dense",
                "output.dense",
            ]
        } else {
            [
                "attention.q_proj",
                "attention.k_proj",
                "attention.v_proj",
                "attention.o_proj",
                "mlp.fc1",
                "mlp.fc2",
            ]
        }
    }

    fn local_key(self, stem: &str) -> String {
        if self.legacy {
            format!("{stem}.attention.attention.relative_position_bias.{TABLE}")
        } else {
            format!("{stem}.relative_position_bias.{TABLE}")
        }
    }

    fn shared_key(self) -> String {
        if self.legacy {
            format!("beit.encoder.relative_position_bias.{TABLE}")
        } else {
            format!("beit.shared_position_bias.{TABLE}")
        }
    }

    fn pool_norm(self) -> &'static str {
        if self.mean {
            "beit.pooler.layernorm"
        } else {
            "beit.layernorm"
        }
    }
}

fn tensor(weights: &mut Weights, key: &str, dims: &[usize], offset: f32, step: f32) {
    let seed = weights.len();
    let values = (0..dims.iter().product())
        .map(|i| offset + (((i * 13 + seed * 17 + i * i) % 29) as f32 - 14.) * step)
        .collect();
    weights.insert(
        key.to_owned(),
        SourceTensor {
            shape: dims.to_vec(),
            values,
        },
    );
}

fn affine(weights: &mut Weights, stem: &str, output: usize, input: usize, bias: bool) {
    tensor(
        weights,
        &format!("{stem}.weight"),
        &[output, input],
        0.,
        0.035,
    );
    if bias {
        tensor(weights, &format!("{stem}.bias"), &[output], 0., 0.025);
    }
}

fn normalize(weights: &mut Weights, stem: &str) {
    tensor(weights, &format!("{stem}.weight"), &[HIDDEN], 1., 0.017);
    tensor(weights, &format!("{stem}.bias"), &[HIDDEN], 0., 0.023);
}

fn fixture(profile: Profile) -> Weights {
    let mut w = Weights::new();
    tensor(
        &mut w,
        &format!("{EMBEDDING}.weight"),
        &[HIDDEN, CHANNELS, PATCH, PATCH],
        0.,
        0.026,
    );
    tensor(&mut w, &format!("{EMBEDDING}.bias"), &[HIDDEN], 0., 0.031);
    tensor(&mut w, CLASS, &[1, 1, HIDDEN], 0., 0.036);
    if profile.absolute {
        tensor(&mut w, POSITIONS, &[1, TOKENS, HIDDEN], 0., 0.033);
    }
    if profile.shared {
        tensor(
            &mut w,
            &profile.shared_key(),
            &[TABLE_ROWS, HEADS],
            0.,
            0.13,
        );
    }
    let width = HEADS * profile.head_dim;
    for i in 0..LAYERS {
        let stem = profile.stem(i);
        let [q, k, v, o, up, down] = profile.projections().map(|p| format!("{stem}.{p}"));
        normalize(&mut w, &format!("{stem}.layernorm_before"));
        normalize(&mut w, &format!("{stem}.layernorm_after"));
        affine(&mut w, &q, width, HIDDEN, true);
        affine(&mut w, &k, width, HIDDEN, false);
        affine(&mut w, &v, width, HIDDEN, true);
        affine(&mut w, &o, HIDDEN, width, true);
        affine(&mut w, &up, INTERMEDIATE, HIDDEN, true);
        affine(&mut w, &down, HIDDEN, INTERMEDIATE, true);
        if profile.local {
            tensor(
                &mut w,
                &profile.local_key(&stem),
                &[TABLE_ROWS, HEADS],
                0.,
                0.15,
            );
        }
        if profile.scales {
            tensor(&mut w, &format!("{stem}.lambda_1"), &[HIDDEN], 0.6, 0.035);
            tensor(&mut w, &format!("{stem}.lambda_2"), &[HIDDEN], 0.7, 0.032);
        }
    }
    normalize(&mut w, profile.pool_norm());
    affine(&mut w, "classifier", LABELS, HIDDEN, true);
    w
}

fn scalar_tokens(
    weights: &Weights,
    profile: Profile,
    pixels: &[f32],
    mask: Option<&[u8]>,
) -> Vec<Vec<f32>> {
    let mut tokens = vec![weights[CLASS].values.clone()];
    for top in (0..IMAGE).step_by(PATCH) {
        for left in (0..IMAGE).step_by(PATCH) {
            let mut patch = Vec::new();
            for c in 0..CHANNELS {
                for y in top..top + PATCH {
                    for x in left..left + PATCH {
                        patch.push(pixels[(c * IMAGE + y) * IMAGE + x]);
                    }
                }
            }
            let masked = mask.is_some_and(|mask| mask[tokens.len() - 1] != 0);
            tokens.push(if masked {
                weights["beit.embeddings.mask_token"].values.clone()
            } else {
                linear(weights, EMBEDDING, &patch)
            });
        }
    }
    if let Some(position) = weights.get(POSITIONS) {
        for (x, p) in tokens.iter_mut().flatten().zip(&position.values) {
            *x += p;
        }
    }
    let shared = weights.get(&profile.shared_key());
    for i in 0..LAYERS {
        let stem = profile.stem(i);
        let [q, k, v, o, up, down] = profile.projections().map(|p| format!("{stem}.{p}"));
        let local = weights.get(&profile.local_key(&stem));
        let normalized: Vec<_> = tokens
            .iter()
            .map(|x| norm(weights, &format!("{stem}.layernorm_before"), x, EPSILON))
            .collect();
        let queries: Vec<_> = normalized.iter().map(|x| linear(weights, &q, x)).collect();
        let values: Vec<_> = normalized.iter().map(|x| linear(weights, &v, x)).collect();
        let keys: Vec<Vec<f32>> = normalized
            .iter()
            .map(|x| {
                weights[&format!("{k}.weight")]
                    .values
                    .chunks_exact(HIDDEN)
                    .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
                    .collect()
            })
            .collect();
        for (query, token) in tokens.iter_mut().enumerate() {
            let mut context = Vec::new();
            for head in 0..HEADS {
                let start = head * profile.head_dim;
                let end = start + profile.head_dim;
                let mut scores = [0.; TOKENS];
                for (key, score) in scores.iter_mut().enumerate() {
                    let row = INDICES[query][key];
                    let positional = |table: Option<&SourceTensor>| {
                        table.map_or(0., |t| t.values[row * HEADS + head])
                    };
                    let dot: f32 = queries[query][start..end]
                        .iter()
                        .zip(&keys[key][start..end])
                        .map(|(q, k)| q * k)
                        .sum();
                    *score = dot / (profile.head_dim as f32).sqrt()
                        + (positional(local) + positional(shared));
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps = scores.map(|x| (x - max).exp());
                let z = exps.iter().sum::<f32>();
                for d in start..end {
                    context.push(values.iter().zip(exps).map(|(v, exp)| v[d] * exp / z).sum());
                }
            }
            let scale = |role: &str, j| {
                weights
                    .get(&format!("{stem}.{role}"))
                    .map_or(1., |w| w.values[j])
            };
            for (j, v) in linear(weights, &o, &context).into_iter().enumerate() {
                token[j] += scale("lambda_1", j) * v;
            }
            let y = norm(weights, &format!("{stem}.layernorm_after"), token, EPSILON);
            let y: Vec<_> = linear(weights, &up, &y)
                .into_iter()
                .map(gelu_exact)
                .collect();
            for (j, v) in linear(weights, &down, &y).into_iter().enumerate() {
                token[j] += scale("lambda_2", j) * v;
            }
        }
    }
    tokens
}

fn scalar_logits(weights: &Weights, profile: Profile, pixels: &[f32]) -> Vec<f32> {
    let tokens = scalar_tokens(weights, profile, pixels, None);
    let pooled = if profile.mean {
        (0..HIDDEN)
            .map(|d| tokens[1..].iter().map(|x| x[d]).sum::<f32>() / (TOKENS - 1) as f32)
            .collect()
    } else {
        tokens[0].clone()
    };
    linear(
        weights,
        "classifier",
        &norm(weights, profile.pool_norm(), &pooled, EPSILON),
    )
}

#[test]
fn beit_native_preserves_relative_tables_and_original_pooling() {
    let shape = [1, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| ((i * 7 + i * i) % 31) as f32 * 0.075 - 0.89)
        .collect();
    for profile in [
        LOCAL,
        SHARED,
        Profile {
            local: true,
            shared: true,
            legacy: false,
            ..LOCAL
        },
        Profile {
            shared: false,
            absolute: false,
            ..SHARED
        },
    ] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(profile);
        write_mapped_checkpoint(
            root.path(),
            &w,
            &profile.config(),
            |key| Some(key.into()),
            &[],
        );
        let imported = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{profile:?}: {error:#}"));
        assert_eq!(imported.pixel_dimensions, Some((IMAGE, IMAGE)));
        assert_eq!(imported.num_labels, LABELS);
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        let file = std::fs::read(root.path().join("model.safetensors")).unwrap();
        let body = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..body]).unwrap();
        for (name, tensor) in &w {
            let weight = imported.weights.named_initializer(name).unwrap();
            let weight = weight.weight();
            let range = &header[name.as_str()]["data_offsets"];
            let start = body + range[0].as_u64().unwrap() as usize;
            let end = body + range[1].as_u64().unwrap() as usize;
            assert_eq!(weight.dims(), tensor.shape);
            assert_eq!(weight.dtype(), DataType::Float32);
            let (_, offset, len) = imported.weights.external_mmap_provenance(weight).unwrap();
            assert_eq!((offset, len), (start, end - start), "{name}");
            assert_eq!(imported.weights.bytes(weight).unwrap(), &file[start..end]);
        }
        let expected = scalar_logits(&w, profile, &pixels);
        let input = Tensor::from_f32(&shape, &pixels).unwrap();
        for optimization in ["none", "all"] {
            let mut runtime = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            assert_eq!(runtime.outputs()[0].name, "logits");
            let out = runtime.run(&[("pixel_values", &input)]).unwrap();
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].shape, [1, LABELS]);
            for (actual, expected) in out[0].to_vec_f32().into_iter().zip(&expected) {
                assert!(
                    (actual - expected).abs() < 5e-4,
                    "{profile:?} ({optimization}): Native {actual}, scalar oracle {expected}"
                );
            }
        }
    }
}

#[test]
fn beit_rejects_mismatched_table_or_unsupported_route_and_geometry() {
    let profile = LOCAL;
    let mut w = fixture(profile);
    let table = profile.local_key(&profile.stem(1));
    w.get_mut(&table).unwrap().shape = vec![HEADS, TABLE_ROWS];
    let error = |path: &Path| {
        format!(
            "{:#}",
            import_image_classification_checkpoint(
                path,
                Arc::new(Admission),
                ImportOptions::default()
            )
            .err()
            .expect("BEiT import must reject this fixture")
        )
    };
    let root = tempfile::tempdir().unwrap();
    let mut config = profile.config();
    write_mapped_checkpoint(root.path(), &w, &config, |key| Some(key.into()), &[]);
    let message = error(root.path());
    assert!(
        message.contains(&table) && message.contains("expected Float32 [12, 2]"),
        "{message}"
    );

    let feature =
        import_image_feature_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("BEiT feature import must also reject the malformed table");
    assert!(format!("{feature:#}").contains(&table), "{feature:#}");

    config["image_size"] = json!([IMAGE, IMAGE + PATCH]);
    write_mapped_checkpoint(root.path(), &w, &config, |key| Some(key.into()), &[]);
    assert!(error(root.path()).contains("not square"));
    config["image_size"] = json!(IMAGE);
    config["use_mask_token"] = json!(true);
    write_mapped_checkpoint(root.path(), &w, &config, |key| Some(key.into()), &[]);
    assert!(error(root.path()).contains("use_mask_token=true"));
}

fn data2vec_config(profile: Profile) -> Value {
    let mut cfg = profile.config();
    cfg["model_type"] = json!("data2vec-vision");
    cfg["architectures"] = json!(["Data2VecVisionForImageClassification"]);
    cfg["is_decoder"] = json!(false);
    cfg
}

fn data2vec_tensor_name(key: &str) -> String {
    key.strip_prefix("beit.").map_or_else(
        || key.to_owned(),
        |relative| format!("data2vec_vision.{relative}"),
    )
}

#[test]
fn data2vec_vision_classifier_binds_original_namespace_and_pooling() {
    let shape = [1, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| (i as f32 * 0.37).sin() - 0.61)
        .collect();
    for profile in [
        LOCAL,
        Profile {
            mean: false,
            local: false,
            shared: true,
            absolute: true,
            ..LOCAL
        },
    ] {
        let w = fixture(profile);
        let dir = tempfile::tempdir().unwrap();
        write_mapped_checkpoint(
            dir.path(),
            &w,
            &data2vec_config(profile),
            |key| Some(data2vec_tensor_name(key)),
            &[],
        );
        let model = import_image_classification_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{profile:?}: {e:#}"));
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(
            model
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        for key in [
            EMBEDDING.to_owned() + ".weight",
            profile.pool_norm().to_owned() + ".weight",
            if profile.local {
                profile.local_key(&profile.stem(0))
            } else {
                profile.shared_key()
            },
        ] {
            let weight = model
                .weights
                .named_initializer(&data2vec_tensor_name(&key))
                .unwrap();
            let expected: Vec<_> = w[&key]
                .values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            assert_eq!(
                model.weights.bytes(weight.weight()).unwrap(),
                expected.as_slice()
            );
            assert!(
                model
                    .weights
                    .external_mmap_provenance(weight.weight())
                    .is_some()
            );
        }
        let expected: Vec<_> = pixels
            .chunks_exact(CHANNELS * IMAGE * IMAGE)
            .flat_map(|row| scalar_logits(&w, profile, row))
            .collect();
        let input = Tensor::from_f32(&shape, &pixels).unwrap();
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let out = session.run(&[("pixel_values", &input)]).unwrap();
            assert_eq!(out[0].shape, [1, LABELS]);
            for (a, b) in out[0].to_vec_f32().into_iter().zip(&expected) {
                assert!(
                    (a - b).abs() < 5e-4,
                    "{profile:?} ({optimization}): {a} != {b}"
                );
            }
        }
    }
}

#[test]
fn data2vec_vision_rejects_non_classifier_and_unrecognized_layouts() {
    let dir = tempfile::tempdir().unwrap();
    let w = fixture(LOCAL);
    for (field, value, renamed, expected) in [
        (
            "architectures",
            json!(["Data2VecVisionModel"]),
            true,
            "Data2VecVisionForImageClassification",
        ),
        ("is_decoder", json!(true), true, "is_decoder=true"),
        ("head_dim", json!(3), true, "does not use head_dim=3"),
        (
            "is_decoder",
            json!(false),
            false,
            "data2vec_vision.embeddings.patch_embeddings.projection.weight",
        ),
    ] {
        let mut cfg = data2vec_config(LOCAL);
        cfg[field] = value;
        write_mapped_checkpoint(
            dir.path(),
            &w,
            &cfg,
            |key| {
                Some(if renamed {
                    data2vec_tensor_name(key)
                } else {
                    key.into()
                })
            },
            &[],
        );
        let Err(err) = import_image_classification_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        ) else {
            panic!("accepted unsupported Data2Vec Vision source: {expected}");
        };
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
}

#[test]
fn relative_bias_features_keep_final_rows_and_omit_unused_weights() {
    let shape = [1, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| (i as f32 * 0.39).cos())
        .collect();
    for (profile, data2vec, classifier, include_pooler) in [
        (
            Profile {
                legacy: true,
                head_dim: HIDDEN / HEADS,
                ..SHARED
            },
            true,
            false,
            false,
        ),
        (LOCAL, true, false, false),
        (LOCAL, false, false, true),
        (LOCAL, false, true, true),
    ] {
        let mut cfg = if data2vec {
            data2vec_config(profile)
        } else {
            profile.config()
        };
        if !classifier {
            cfg["architectures"] = if data2vec {
                json!(["Data2VecVisionModel"])
            } else {
                json!(["BeitModel"])
            };
        }
        let mask_token = !classifier && profile.mean;
        if mask_token {
            cfg["use_mask_token"] = json!(true);
        }
        let mut w = fixture(profile);
        if mask_token {
            tensor(
                &mut w,
                "beit.embeddings.mask_token",
                &[1, 1, HIDDEN],
                2.,
                0.13,
            );
        }
        let source_key = |key: &str| {
            if !classifier {
                key.strip_prefix("beit.").unwrap_or(key).to_owned()
            } else if data2vec {
                data2vec_tensor_name(key)
            } else {
                key.to_owned()
            }
        };
        let dir = tempfile::tempdir().unwrap();
        write_mapped_checkpoint(
            dir.path(),
            &w,
            &cfg,
            |key| {
                ((classifier || !key.starts_with("classifier."))
                    && (include_pooler || !key.starts_with("beit.pooler.")))
                .then(|| source_key(key))
            },
            &[],
        );
        let model = import_image_feature_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| {
            panic!("{profile:?}, data2vec={data2vec}, classifier={classifier}: {e:#}")
        });
        assert_eq!(model.pixel_dimensions, Some((IMAGE, IMAGE)));
        assert_eq!(
            model.layout,
            ImageFeatureLayout::Tokens {
                sequence_length: TOKENS,
                hidden_size: HIDDEN
            }
        );
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(
            model
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        for key in [
            "classifier.weight",
            "beit.pooler.layernorm.weight",
            "beit.embeddings.mask_token",
        ] {
            assert!(
                model.weights.named_initializer(&source_key(key)).is_none(),
                "{key}"
            );
        }
        let stem_name = source_key(&format!("{EMBEDDING}.weight"));
        let stem = model.weights.named_initializer(&stem_name).unwrap();
        assert!(
            model
                .weights
                .external_mmap_provenance(stem.weight())
                .is_some()
        );
        assert_eq!(
            model
                .weights
                .named_initializer(&source_key("beit.layernorm.weight"))
                .is_some(),
            !profile.mean,
        );
        let mut expected = scalar_tokens(&w, profile, &pixels, None);
        if !profile.mean {
            for row in &mut expected {
                *row = norm(&w, profile.pool_norm(), row, EPSILON);
            }
        }
        let input = Tensor::from_f32(&shape, &pixels).unwrap();
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            assert_eq!(session.outputs()[0].name, "hidden_states");
            let out = session.run(&[("pixel_values", &input)]).unwrap();
            assert_eq!(out[0].shape, [1, TOKENS, HIDDEN]);
            for (a, b) in out[0]
                .to_vec_f32()
                .into_iter()
                .zip(expected.iter().flatten())
            {
                assert!(
                    (a - b).abs() < 5e-4,
                    "{profile:?} ({optimization}): {a} != {b}"
                );
            }
        }
    }
}

const VISUAL_VOCAB: usize = 7;

fn masked_image_config(profile: Profile) -> Value {
    let mut cfg = profile.config();
    cfg["architectures"] = json!(["BeitForMaskedImageModeling"]);
    cfg["use_mask_token"] = json!(true);
    cfg["vocab_size"] = json!(VISUAL_VOCAB);
    cfg
}

fn masked_image_weights(profile: Profile) -> Weights {
    let mut w = fixture(profile);
    for key in [
        "classifier.weight",
        "classifier.bias",
        "beit.pooler.layernorm.weight",
        "beit.pooler.layernorm.bias",
    ] {
        w.remove(key);
    }
    tensor(
        &mut w,
        "beit.embeddings.mask_token",
        &[1, 1, HIDDEN],
        0.4,
        0.047,
    );
    normalize(&mut w, "layernorm");
    affine(&mut w, "lm_head", VISUAL_VOCAB, HIDDEN, true);
    w
}

#[test]
fn beit_masked_image_matches_all_patch_logits_for_mixed_and_empty_masks() {
    let shape = [1, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| (i as f32 * 0.17).cos())
        .collect();
    let input = Tensor::from_f32(&shape, &pixels).unwrap();
    for profile in [
        Profile {
            local: false,
            shared: true,
            ..LOCAL
        },
        SHARED,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let w = masked_image_weights(profile);
        write_mapped_checkpoint(
            dir.path(),
            &w,
            &masked_image_config(profile),
            |key| Some(key.into()),
            &[],
        );
        let model = import_beit_masked_image_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{profile:?}: {e:#}"));
        assert_eq!(model.pixel_dimensions, (IMAGE, IMAGE));
        assert_eq!(model.patch_count, TOKENS - 1);
        assert_eq!(model.vocabulary_size, VISUAL_VOCAB);
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(
            model
                .graph
                .nodes()
                .values()
                .all(|node| node.is_default_domain())
        );
        for key in ["beit.embeddings.mask_token", "lm_head.weight"] {
            let weight = model.weights.named_initializer(key).unwrap();
            let expected: Vec<_> = w[key].values.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(
                model.weights.bytes(weight.weight()).unwrap(),
                expected.as_slice()
            );
            assert!(
                model
                    .weights
                    .external_mmap_provenance(weight.weight())
                    .is_some()
            );
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            assert_eq!(session.outputs()[0].name, "logits");
            let mut previous = None;
            for mask in [[0, 0, 0, 0], [1, 0, 0, 1], [1, 1, 1, 1]] {
                let expected: Vec<_> = scalar_tokens(&w, profile, &pixels, Some(&mask))
                    .into_iter()
                    .skip(1)
                    .flat_map(|row| {
                        let row = if profile.mean {
                            row
                        } else {
                            norm(&w, "beit.layernorm", &row, EPSILON)
                        };
                        linear(&w, "lm_head", &norm(&w, "layernorm", &row, EPSILON))
                    })
                    .collect();
                let mask_input =
                    Tensor::from_raw(DataType::Bool, vec![1, TOKENS - 1], &mask).unwrap();
                let out = session
                    .run(&[("pixel_values", &input), ("bool_masked_pos", &mask_input)])
                    .unwrap();
                assert_eq!(out[0].shape, [1, TOKENS - 1, VISUAL_VOCAB]);
                let logits = out[0].to_vec_f32();
                for (a, b) in logits.iter().zip(&expected) {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{profile:?} ({optimization}) {mask:?}: {a} != {b}"
                    );
                }
                if let Some(prior) = previous.as_ref() {
                    assert_ne!(&logits, prior);
                }
                previous = Some(logits);
            }
            let wrong_shape =
                Tensor::from_raw(DataType::Bool, vec![1, TOKENS], &[0; TOKENS]).unwrap();
            assert!(
                session
                    .run(&[("pixel_values", &input), ("bool_masked_pos", &wrong_shape)])
                    .is_err()
            );
        }
    }
}

#[test]
fn beit_masked_image_requires_the_original_head_and_mask_token() {
    let dir = tempfile::tempdir().unwrap();
    let w = masked_image_weights(LOCAL);
    for (field, value, missing, message) in [
        (
            "use_mask_token",
            json!(false),
            None,
            "requires use_mask_token=true",
        ),
        ("vocab_size", json!(0), None, "vocab_size=0"),
        (
            "vocab_size",
            json!(VISUAL_VOCAB),
            Some("beit.embeddings.mask_token"),
            "missing checkpoint tensor",
        ),
        (
            "vocab_size",
            json!(VISUAL_VOCAB + 1),
            None,
            "lm_head.weight",
        ),
    ] {
        let mut cfg = masked_image_config(LOCAL);
        cfg[field] = value;
        write_mapped_checkpoint(
            dir.path(),
            &w,
            &cfg,
            |key| (Some(key) != missing).then(|| key.to_owned()),
            &[],
        );
        let Err(err) = import_beit_masked_image_checkpoint(
            dir.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        ) else {
            panic!("accepted invalid masked BEiT checkpoint: {message}");
        };
        assert!(format!("{err:#}").contains(message), "{err:#}");
    }
}
