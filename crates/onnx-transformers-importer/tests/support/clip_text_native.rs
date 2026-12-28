use super::{
    Admission, SourceTensor, Weights, linear, norm, write_mapped_checkpoint_with_positions,
};
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_clip_text_checkpoint, import_clip_text_conditioning,
    import_sam3_prompt_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, sync::Arc};

const HIDDEN: usize = 6;
const HEADS: usize = 2;
const VOCAB: usize = 12;
const POSITIONS: usize = 7;
const INNER: usize = 8;
const PROJECTED: usize = 4;
const EPS: f32 = 1e-5;
const TOKENS: &str = "embeddings.token_embedding.weight";
const POS: &str = "embeddings.position_embedding.weight";
const OUT: &str = "text_projection.weight";

pub(super) fn config(class: &str, eos: u32) -> Value {
    json!({
        "model_type":"clip_text_model", "architectures":[class], "dtype":"float32",
        "vocab_size":VOCAB, "max_position_embeddings":POSITIONS, "hidden_size":HIDDEN,
        "num_attention_heads":HEADS, "intermediate_size":INNER, "num_hidden_layers":1,
        "projection_dim":PROJECTED, "eos_token_id":eos, "hidden_act":"quick_gelu"
    })
}

pub(super) fn fixture(projected: bool) -> Weights {
    let mut weights = Weights::new();
    let mut state = 0x9fe0_b35cu32;
    let mut put = |name: String, shape: &[usize], center: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                center + (state >> 24) as f32 * (0.8 / 255.) - 0.4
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
    put(TOKENS.into(), &[VOCAB, HIDDEN], 0.);
    put(POS.into(), &[POSITIONS, HIDDEN], 0.);
    for role in [
        "encoder.layers.0.layer_norm1",
        "encoder.layers.0.layer_norm2",
        "final_layer_norm",
    ] {
        put(format!("{role}.weight"), &[HIDDEN], 1.);
        put(format!("{role}.bias"), &[HIDDEN], 0.);
    }
    for (role, n, k) in [
        ("self_attn.q_proj", HIDDEN, HIDDEN),
        ("self_attn.k_proj", HIDDEN, HIDDEN),
        ("self_attn.v_proj", HIDDEN, HIDDEN),
        ("self_attn.out_proj", HIDDEN, HIDDEN),
        ("mlp.fc1", INNER, HIDDEN),
        ("mlp.fc2", HIDDEN, INNER),
    ] {
        let stem = format!("encoder.layers.0.{role}");
        put(format!("{stem}.weight"), &[n, k], 0.);
        put(format!("{stem}.bias"), &[n], 0.);
    }
    if projected {
        put(OUT.into(), &[PROJECTED, HIDDEN], 0.);
    }
    weights
}

pub(super) fn reference(w: &Weights, ids: &[i64], keep: &[i64]) -> Vec<Vec<f32>> {
    reference_with_attention(w, ids, keep, true, |x| x / (1. + (-1.702 * x).exp()))
}

pub(super) fn reference_with_attention(
    w: &Weights,
    ids: &[i64],
    keep: &[i64],
    causal: bool,
    activation: impl Fn(f32) -> f32,
) -> Vec<Vec<f32>> {
    let mut rows: Vec<Vec<f32>> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            (0..HIDDEN)
                .map(|d| w[TOKENS].values[id as usize * HIDDEN + d] + w[POS].values[i * HIDDEN + d])
                .collect()
        })
        .collect();
    let attn: Vec<_> = rows
        .iter()
        .map(|row| norm(w, "encoder.layers.0.layer_norm1", row, EPS))
        .collect();
    let project = |role: &str| {
        attn.iter()
            .map(|x| linear(w, &format!("encoder.layers.0.self_attn.{role}"), x))
            .collect::<Vec<_>>()
    };
    let (q, k, v) = (project("q_proj"), project("k_proj"), project("v_proj"));
    let width = HIDDEN / HEADS;
    for (t, row) in rows.iter_mut().enumerate() {
        let mut context = [0.; HIDDEN];
        for head in 0..HEADS {
            let d = head * width;
            let score: Vec<f32> = k
                .iter()
                .enumerate()
                .map(|(j, key)| {
                    if (causal && j > t) || keep[j] == 0 {
                        f32::MIN
                    } else {
                        (d..d + width).map(|i| q[t][i] * key[i]).sum::<f32>()
                            * (width as f64).sqrt().recip() as f32
                    }
                })
                .collect();
            let max = score.iter().copied().fold(f32::MIN, f32::max);
            let p: Vec<_> = score.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = p.iter().sum();
            for (lane, result) in context.iter_mut().enumerate().skip(d).take(width) {
                *result = v.iter().zip(&p).map(|(v, p)| v[lane] * (p / sum)).sum();
            }
        }
        let output = linear(w, "encoder.layers.0.self_attn.out_proj", &context);
        row.iter_mut().zip(output).for_each(|(a, b)| *a += b);
        let normed = norm(w, "encoder.layers.0.layer_norm2", row, EPS);
        let inner: Vec<_> = linear(w, "encoder.layers.0.mlp.fc1", &normed)
            .into_iter()
            .map(&activation)
            .collect();
        let output = linear(w, "encoder.layers.0.mlp.fc2", &inner);
        row.iter_mut().zip(output).for_each(|(a, b)| *a += b);
        *row = norm(w, "final_layer_norm", row, EPS);
    }
    rows
}

#[test]
fn clip_text_uses_causal_attention_and_source_eos_pooling_for_each_layout() {
    let ids = [[1, 5, 11, 5, 11], [3, 10, 4, 1, 10]];
    let keep = [[0, 1, 1, 1, 0], [1, 1, 0, 1, 1]];
    for (projected, paired, eos, chosen) in [
        (false, false, 5, [1, 0]),
        (true, false, 5, [1, 0]),
        (true, true, 2, [2, 1]),
    ] {
        let root = tempfile::tempdir().unwrap();
        let weights = fixture(projected);
        let mut cfg = config(
            if projected {
                "CLIPTextModelWithProjection"
            } else {
                "CLIPTextModel"
            },
            eos,
        );
        let prefix = if projected { "text_model." } else { "" };
        let positions_key = format!("{prefix}embeddings.position_ids");
        let positions: Vec<_> = (0..POSITIONS as i64).collect();
        if paired {
            cfg["architectures"] = Value::Null;
            cfg["add_cross_attention"] = json!(false);
            cfg["torch_dtype"] = Value::Null;
            cfg.as_object_mut().unwrap().remove("dtype");
            cfg["projection_dim"] = json!(2);
            cfg = json!({
                "model_type":"clip", "architectures":["CLIPModel"], "text_config":cfg,
                "text_config_dict":null, "vision_config":{"model_type":"clip_vision_model"},
                "projection_dim":PROJECTED, "torch_dtype":"float32"
            });
        }
        let disk = |key: &str| {
            if key == OUT {
                key.into()
            } else {
                format!("{prefix}{key}")
            }
        };
        let unrelated = [("vision_model.sample.weight", &[1][..], &[0.1][..])];
        write_mapped_checkpoint_with_positions(
            root.path(),
            &weights,
            &cfg,
            |name| Some(disk(name)),
            if paired { &unrelated } else { &[] },
            Some((&positions_key, &positions)),
        );
        let imported =
            import_clip_text_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.max_sequence_length, POSITIONS);
        assert_eq!(imported.vocab_size, VOCAB);
        assert_eq!(imported.projected_width, projected.then_some(PROJECTED));
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        assert!(imported.weights.named_initializer(&positions_key).is_none());
        assert!(imported.weights.named_initializer(unrelated[0].0).is_none());
        let file = fs::read(root.path().join("model.safetensors")).unwrap();
        let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..start]).unwrap();
        for (role, data) in &weights {
            let key = disk(role);
            let bound = imported.weights.named_initializer(&key).unwrap();
            let (_, offset, len) = imported
                .weights
                .external_mmap_provenance(bound.weight())
                .unwrap();
            assert_eq!(bound.weight().dims(), data.shape);
            assert_eq!(
                (offset, len),
                (
                    start + header[&key]["data_offsets"][0].as_u64().unwrap() as usize,
                    data.values.len() * 4,
                )
            );
        }
        let rows: Vec<_> = ids
            .iter()
            .zip(keep)
            .map(|(ids, keep)| reference(&weights, ids, &keep))
            .collect();
        let hidden: Vec<_> = rows.iter().flatten().flatten().copied().collect();
        let pooled: Vec<_> = rows
            .iter()
            .zip(chosen)
            .flat_map(|(r, i)| {
                let x = &r[i];
                if projected {
                    weights[OUT]
                        .values
                        .chunks_exact(HIDDEN)
                        .map(|w| w.iter().zip(x).map(|(a, b)| a * b).sum())
                        .collect()
                } else {
                    x.clone()
                }
            })
            .collect();
        // The one-block fixture exposes raw token plus position embeddings
        // before its final block. The projected pool must still use its output.
        let mut before = Vec::new();
        for batch in ids {
            for (pos, id) in batch.into_iter().enumerate() {
                for d in 0..HIDDEN {
                    before.push(
                        weights[TOKENS].values[id as usize * HIDDEN + d]
                            + weights[POS].values[pos * HIDDEN + d],
                    );
                }
            }
        }
        let selected = import_clip_text_conditioning(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            Some(1.try_into().unwrap()),
        )
        .unwrap();
        assert!(
            import_clip_text_conditioning(
                root.path(),
                Arc::new(Admission),
                ImportOptions::default(),
                Some(2.try_into().unwrap())
            )
            .is_err()
        );
        if !projected {
            assert!(
                selected
                    .weights
                    .named_initializer(&disk("encoder.layers.0.self_attn.q_proj.weight"))
                    .is_none()
            );
        }
        let ids = Tensor::from_i64(&[2, 5], ids.as_flattened()).unwrap();
        let mask = Tensor::from_i64(&[2, 5], keep.as_flattened()).unwrap();
        let mut conditioned = InferenceSession::builder()
            .model_graph(selected.graph, selected.weights)
            .execution_provider(crate::cpu_for_test("all"))
            .build()
            .unwrap();
        let features = conditioned
            .run(&[("input_ids", &ids), ("attention_mask", &mask)])
            .unwrap();
        assert_eq!(features.len(), 1 + usize::from(projected));
        assert_eq!(features.last().unwrap().to_vec_f32(), before);
        if projected {
            let actual = features[0].to_vec_f32();
            assert_eq!(actual.len(), pooled.len());
            for (a, b) in actual.iter().zip(&pooled) {
                assert!((a - b).abs() < 5e-5);
            }
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .execution_provider(crate::cpu_for_test(optimization))
                .build()
                .unwrap();
            let output_names: Vec<_> = session
                .outputs()
                .iter()
                .map(|slot| slot.name.as_str())
                .collect();
            assert_eq!(
                output_names,
                if projected {
                    ["text_embeds", "last_hidden_state"]
                } else {
                    ["last_hidden_state", "pooler_output"]
                }
            );
            let out = session
                .run(&[("input_ids", &ids), ("attention_mask", &mask)])
                .unwrap();
            if projected {
                assert_eq!(out[0].shape, [2, PROJECTED]);
                assert_eq!(out[1].shape, [2, 5, HIDDEN]);
            } else {
                assert_eq!(out[0].shape, [2, 5, HIDDEN]);
                assert_eq!(out[1].shape, [2, HIDDEN]);
            }
            let expected = if projected {
                [&pooled, &hidden]
            } else {
                [&hidden, &pooled]
            };
            for (tensor, expected) in out.iter().zip(expected) {
                let values = tensor.to_vec_f32();
                assert_eq!(values.len(), expected.len());
                for (n, (&a, &b)) in values.iter().zip(expected).enumerate() {
                    assert!((a - b).abs() < 5e-5, "element {n}: Native={a} scalar={b}");
                }
            }
        }
    }
}

#[test]
fn sam3_prompt_projects_all_causal_clip_rows_at_detector_width() {
    let root = tempfile::tempdir().unwrap();
    let weights = fixture(true);
    let cfg = json!({
        "model_type":"sam3","architectures":["Sam3Model"],"dtype":"float32",
        "text_config":config("CLIPTextModelWithProjection", 2),
        "detr_encoder_config":{"hidden_size":2}
    });
    let bias = [1., -0.5];
    let matrix = [1., 0., 0.5, 0., 0., 0., 0., 1., 0., 0., 0.25, 0.];
    write_mapped_checkpoint_with_positions(
        root.path(),
        &weights,
        &cfg,
        |name| {
            Some(if name == OUT {
                format!("text_encoder.{name}")
            } else {
                format!("text_encoder.text_model.{name}")
            })
        },
        &[
            (OUT, &[2, HIDDEN], &matrix),
            ("text_projection.bias", &[2], &bias),
            ("vision_encoder.unused.weight", &[1], &[1.]),
        ],
        None,
    );
    let model =
        import_sam3_prompt_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.projection_width, 2);
    assert!(model.weights.named_initializer(OUT).is_some());
    assert!(
        model
            .weights
            .named_initializer("text_encoder.text_projection.weight")
            .is_none()
    );
    assert!(
        model
            .weights
            .named_initializer("vision_encoder.unused.weight")
            .is_none()
    );
    let ids = [1, 5, 11, 5, 11];
    let keep = [1, 0, 1, 1, 0];
    let expected = reference(&weights, &ids, &keep);
    let expected_prompt = expected
        .iter()
        .flat_map(|row| {
            matrix
                .chunks_exact(HIDDEN)
                .zip(bias)
                .map(move |(w, b)| b + w.iter().zip(row).map(|(a, b)| a * b).sum::<f32>())
        })
        .collect::<Vec<_>>();
    let ids = Tensor::from_i64(&[1, 5], &ids).unwrap();
    let keep = Tensor::from_i64(&[1, 5], &keep).unwrap();
    let mut native = InferenceSession::builder()
        .model_graph(model.graph, model.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let out = native
        .run(&[("input_ids", &ids), ("attention_mask", &keep)])
        .unwrap();
    assert_eq!(native.outputs()[1].name, "pooler_output");
    assert_eq!(out[0].shape, [1, 5, HIDDEN]);
    assert_eq!(out[1].shape, [1, 5, 2]);
    let wrapped = tempfile::tempdir().unwrap();
    let parent = json!({
        "model_type": "sam3_video",
        "architectures": ["Sam3VideoModel"],
        "detector_config": cfg
    });
    write_mapped_checkpoint_with_positions(
        wrapped.path(),
        &weights,
        &parent,
        |name| {
            Some(if name == OUT {
                format!("detector_model.text_encoder.{name}")
            } else {
                format!("detector_model.text_encoder.text_model.{name}")
            })
        },
        &[
            (
                "detector_model.text_projection.weight",
                &[2, HIDDEN],
                &matrix,
            ),
            ("detector_model.text_projection.bias", &[2], &bias),
            ("tracker_neck.unused.weight", &[1], &[1.]),
        ],
        None,
    );
    let imported = import_sam3_prompt_checkpoint(
        wrapped.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap_or_else(|error| panic!("{error:#}"));
    assert_eq!(imported.projection_width, 2);
    assert!(
        imported
            .weights
            .named_initializer("detector_model.text_projection.weight")
            .is_some()
    );
    assert!(
        imported
            .weights
            .named_initializer("tracker_neck.unused.weight")
            .is_none()
    );
    let mut video = InferenceSession::builder()
        .model_graph(imported.graph, imported.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let video = video
        .run(&[("input_ids", &ids), ("attention_mask", &keep)])
        .unwrap();
    assert_eq!(video.len(), out.len());
    for (actual, expected) in video.iter().zip(&out) {
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    for (tensor, want) in out.iter().zip([
        expected.into_iter().flatten().collect::<Vec<_>>(),
        expected_prompt,
    ]) {
        for (actual, expected) in tensor.to_vec_f32().into_iter().zip(want) {
            assert!(
                (actual - expected).abs() < 5e-5,
                "Native={actual} scalar={expected}"
            );
        }
    }
}

#[test]
fn clip_text_rejects_an_invalid_eos_or_missing_original_projection() {
    let root = tempfile::tempdir().unwrap();
    let weights = fixture(false);
    let mut cfg = config("CLIPTextModelWithProjection", VOCAB as u32);
    let write = |cfg: &Value| {
        write_mapped_checkpoint_with_positions(
            root.path(),
            &weights,
            cfg,
            |name| Some(format!("text_model.{name}")),
            &[],
            None,
        )
    };
    let error = || {
        let Err(err) =
            import_clip_text_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        else {
            panic!("must reject invalid CLIP text checkpoint");
        };
        format!("{err:#}")
    };
    write(&cfg);
    assert!(error().contains("eos_token_id"));
    cfg["eos_token_id"] = json!(5);
    write(&cfg);
    assert!(error().contains("text_projection.weight"));
}

#[test]
fn standalone_clip_preserves_half_storage_and_matches_rounded_reference() {
    use nxrt_ir::DataType;
    for (tag, dtype, storage) in [
        ("F16", "float16", DataType::Float16),
        ("BF16", "bfloat16", DataType::BFloat16),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut weights = fixture(false);
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (key, t) in &mut weights {
            let start = body.len();
            for v in &mut t.values {
                let bits = if storage == DataType::Float16 {
                    let x = half::f16::from_f32(*v);
                    *v = x.to_f32();
                    x.to_bits()
                } else {
                    let x = half::bf16::from_f32(*v);
                    *v = x.to_f32();
                    x.to_bits()
                };
                body.extend(bits.to_le_bytes());
            }
            header.insert(
                key.clone(),
                json!({"shape":t.shape,"dtype":tag,"data_offsets":[start,body.len()]}),
            );
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        fs::write(
            dir.path().join("model.safetensors"),
            [(header.len() as u64).to_le_bytes().to_vec(), header, body].concat(),
        )
        .unwrap();
        let cfg = dir.path().join("config.json");
        let mut c = config("CLIPTextModel", 5);
        fs::write(&cfg, serde_json::to_vec(&c).unwrap()).unwrap();
        let import = || {
            import_clip_text_checkpoint(dir.path(), Arc::new(Admission), ImportOptions::default())
        };
        assert!(import().is_err());
        let conditioning = || {
            import_clip_text_conditioning(
                dir.path(),
                Arc::new(Admission),
                ImportOptions::default(),
                None,
            )
        };
        assert!(conditioning().is_err(), "explicit dtype must match storage");
        c.as_object_mut().unwrap().remove("dtype");
        c["torch_dtype"] = json!("float32");
        fs::write(&cfg, serde_json::to_vec(&c).unwrap()).unwrap();
        assert!(import().is_err(), "standalone features stay strict");
        let conditioned = conditioning().unwrap();
        for key in weights.keys() {
            let bound = conditioned.weights.named_initializer(key).unwrap();
            assert_eq!(bound.weight().dtype(), storage);
        }
        c.as_object_mut().unwrap().remove("torch_dtype");
        c["dtype"] = json!(dtype);
        fs::write(&cfg, serde_json::to_vec(&c).unwrap()).unwrap();
        let model = import().unwrap();
        for key in weights.keys() {
            let bound = model.weights.named_initializer(key).unwrap();
            assert_eq!(bound.weight().dtype(), storage);
            assert_eq!(
                model
                    .weights
                    .external_backing_location(bound.weight())
                    .unwrap()
                    .2,
                weights[key].values.len() * 2
            );
        }
        let mut session = InferenceSession::builder()
            .model_graph(model.graph, model.weights)
            .execution_provider(crate::cpu_for_test("all"))
            .build()
            .unwrap();
        let ids = [1, 5, 11, 5, 11];
        let mask = [1, 1, 1, 1, 0];
        let expected = reference(&weights, &ids, &mask);
        let y = session
            .run(&[
                ("input_ids", &Tensor::from_i64(&[1, 5], &ids).unwrap()),
                ("attention_mask", &Tensor::from_i64(&[1, 5], &mask).unwrap()),
            ])
            .unwrap();
        assert_eq!(y[0].shape, [1, 5, HIDDEN]);
        for (a, b) in y[0]
            .to_vec_f32()
            .into_iter()
            .zip(expected.into_iter().flatten())
        {
            assert!((a - b).abs() < 5e-5, "{tag}: {a} vs {b}");
        }
    }
}

#[test]
fn conditioning_accepts_legacy_training_hint_but_preserves_explicit_storage() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config("CLIPTextModel", 2);
    cfg.as_object_mut().unwrap().remove("dtype");
    cfg["torch_dtype"] = json!("float16");
    super::write_mapped_checkpoint(
        root.path(),
        &fixture(false),
        &cfg,
        |name| Some(format!("text_model.{name}")),
        &[],
    );
    let import = || {
        import_clip_text_conditioning(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            Some(std::num::NonZeroUsize::MIN),
        )
    };
    let model = import().unwrap();
    assert!(
        model
            .weights
            .named_initializer("text_model.embeddings.token_embedding.weight")
            .is_some()
    );
    assert!(
        import_clip_text_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .is_err()
    );
    cfg["dtype"] = json!("float16");
    std::fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    assert!(import().is_err());
}
