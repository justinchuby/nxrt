use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, SourceTensor, Weights, linear, norm,
    reference_blocks_with_layout, weights, write_mapped_checkpoint,
    write_mapped_checkpoint_with_positions,
};
use nxrt_ir::DataType;
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_clip_vision_checkpoint, import_image_classification_checkpoint,
    import_image_feature_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const IMAGE: usize = 4;
const PATCH: usize = 2;
const CHANNELS: usize = 3;
const ROWS: usize = 1 + (IMAGE / PATCH) * (IMAGE / PATCH);
const LABELS: usize = 3;
const POSITION_IDS: &str = "vision_model.embeddings.position_ids";
const PROJECTION: usize = 6;

pub(super) fn config() -> Value {
    json!({
        "model_type": "clip",
        "architectures": ["CLIPForImageClassification"],
        "dtype": "float32",
        "id2label": {"0": "a", "1": "b", "2": "c"},
        "vision_config": {
            "model_type": "clip_vision_model",
            "image_size": IMAGE,
            "patch_size": PATCH,
            "num_channels": CHANNELS,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "attention_dropout": 0.1
        },
        "text_config": {"model_type": "clip_text_model"},
        "projection_dim": 8
    })
}

pub(super) fn fixture() -> Weights {
    let mut w = weights();
    w.retain(|name, _| name.starts_with("encoder.layer."));
    for (name, shape, seed) in [
        ("patch", &[HIDDEN, CHANNELS, PATCH, PATCH][..], 3),
        ("cls", &[HIDDEN][..], 4),
        ("positions", &[ROWS, HIDDEN][..], 5),
        ("pre_norm.weight", &[HIDDEN][..], 6),
        ("pre_norm.bias", &[HIDDEN][..], 7),
        ("post_norm.weight", &[HIDDEN][..], 8),
        ("post_norm.bias", &[HIDDEN][..], 9),
        ("classifier.weight", &[LABELS, HIDDEN][..], 10),
        ("classifier.bias", &[LABELS][..], 11),
    ] {
        let shift = if name.contains("_norm.weight") {
            1.
        } else {
            0.
        };
        let values = (0..shape.iter().product())
            .map(|i| ((i * 13 + seed * 5) % 29) as f32 * 0.045 - 0.6 + shift)
            .collect();
        w.insert(
            name.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    }
    w
}

pub(super) fn source_name(name: &str) -> Option<String> {
    let stem = match name {
        "patch" => "embeddings.patch_embedding.weight",
        "cls" => "embeddings.class_embedding",
        "positions" => "embeddings.position_embedding.weight",
        "pre_norm.weight" => "pre_layrnorm.weight",
        "pre_norm.bias" => "pre_layrnorm.bias",
        "post_norm.weight" => "post_layernorm.weight",
        "post_norm.bias" => "post_layernorm.bias",
        name if name.starts_with("classifier.") => return Some(name.to_owned()),
        name => {
            let layer = name
                .replacen("encoder.layer.", "encoder.layers.", 1)
                .replace(".attention.self.query.", ".self_attn.q_proj.")
                .replace(".attention.self.key.", ".self_attn.k_proj.")
                .replace(".attention.self.value.", ".self_attn.v_proj.")
                .replace(".attention.output.dense.", ".self_attn.out_proj.")
                .replace(".attention.output.LayerNorm.", ".layer_norm1.")
                .replace(".output.LayerNorm.", ".layer_norm2.")
                .replace(".intermediate.dense.", ".mlp.fc1.")
                .replace(".output.dense.", ".mlp.fc2.");
            return Some(format!("vision_model.{layer}"));
        }
    };
    Some(format!("vision_model.{stem}"))
}

pub(super) fn reference_tokens(w: &Weights, pixels: &[f32]) -> Vec<Vec<f32>> {
    let mut rows = vec![w["cls"].values.clone()];
    for y in 0..IMAGE / PATCH {
        for x in 0..IMAGE / PATCH {
            let mut patch = Vec::new();
            for c in 0..CHANNELS {
                for dy in 0..PATCH {
                    for dx in 0..PATCH {
                        patch.push(pixels[(c * IMAGE + y * PATCH + dy) * IMAGE + x * PATCH + dx]);
                    }
                }
            }
            rows.push(
                w["patch"]
                    .values
                    .chunks_exact(patch.len())
                    .map(|row| row.iter().zip(&patch).map(|(a, b)| a * b).sum())
                    .collect(),
            );
        }
    }
    for (row, position) in rows
        .iter_mut()
        .zip(w["positions"].values.chunks_exact(HIDDEN))
    {
        for (x, p) in row.iter_mut().zip(position) {
            *x += p;
        }
        *row = norm(w, "pre_norm", row, EPSILON);
    }
    let quick_gelu = |x: f32| x / (1. + (-1.702 * x).exp());
    reference_blocks_with_layout(
        w,
        rows,
        &[1; ROWS],
        EPSILON,
        0..LAYERS,
        (quick_gelu, |_, _, _| 0.),
        true,
    )
}

fn mean(rows: &[Vec<f32>]) -> Vec<f32> {
    (0..HIDDEN)
        .map(|i| rows.iter().map(|row| row[i]).sum::<f32>() / rows.len() as f32)
        .collect()
}

#[test]
fn clip_classifier_uses_unmodified_final_patch_mean_and_original_safetensors_ranges() {
    let root = tempfile::tempdir().unwrap();
    let w = fixture();
    let positions: Vec<_> = (0..ROWS as i64).collect();
    write_mapped_checkpoint_with_positions(
        root.path(),
        &w,
        &config(),
        source_name,
        &[],
        Some((POSITION_IDS, &positions)),
    );
    let file = fs::read(root.path().join("model.safetensors")).unwrap();
    let body = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&file[8..body]).unwrap();
    let imported = import_image_classification_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(imported.pixel_dimensions, Some((IMAGE, IMAGE)));
    assert_eq!(imported.num_labels, LABELS);
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .graph
            .nodes()
            .values()
            .all(|n| n.is_default_domain())
    );
    assert!(imported.weights.named_initializer(POSITION_IDS).is_none());
    let mut mapping = None;
    for (name, tensor) in &w {
        let source = source_name(name).unwrap();
        let bound = imported.weights.named_initializer(&source);
        if name.starts_with("post_norm.") {
            assert!(
                bound.is_none(),
                "unused retrieval pooler must not be in logits graph"
            );
            continue;
        }
        let bound = bound.unwrap();
        let weight = bound.weight();
        assert_eq!(weight.dtype(), DataType::Float32);
        assert_eq!(weight.dims(), tensor.shape);
        let offsets =
            |i: usize| header[source.as_str()]["data_offsets"][i].as_u64().unwrap() as usize;
        let (start, end) = (body + offsets(0), body + offsets(1));
        let (id, offset, len) = imported.weights.external_mmap_provenance(weight).unwrap();
        assert_eq!((offset, len), (start, end - start), "{source}");
        assert_eq!(id, *mapping.get_or_insert(id), "{source}");
        assert_eq!(imported.weights.bytes(weight).unwrap(), &file[start..end]);
    }

    let shape = [1, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| ((i * 11) % 31) as f32 * 0.08 - 0.9)
        .collect();
    let rows = reference_tokens(&w, &pixels);
    let patches = mean(&rows[1..]);
    let expected = linear(&w, "classifier", &patches);
    for wrong in [
        norm(&w, "post_norm", &rows[0], EPSILON),
        mean(&rows),
        norm(&w, "post_norm", &patches, EPSILON),
    ] {
        assert!(
            expected
                .iter()
                .zip(linear(&w, "classifier", &wrong))
                .any(|(a, b)| (a - b).abs() > 0.01),
            "fixture must distinguish patch pooling from an incorrect pooler"
        );
    }
    let input = Tensor::from_f32(&shape, &pixels).unwrap();
    for optimization in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(imported.graph.clone(), imported.weights.clone())
            .execution_provider(crate::cpu_for_test(optimization))
            .build()
            .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(session.outputs()[0].name, "logits");
        let outputs = session.run(&[("pixel_values", &input)]).unwrap();
        let [logits] = outputs.as_slice() else {
            panic!("expected CLIP classifier logits only");
        };
        assert_eq!(logits.shape, [1, LABELS]);
        for (i, (&a, &b)) in logits.to_vec_f32().iter().zip(&expected).enumerate() {
            assert!(
                (a - b).abs() < 5e-4,
                "{optimization} logits[{i}]: Native={a} scalar={b}"
            );
        }
    }
}

fn classification_error(root: &Path) -> String {
    let error =
        import_image_classification_checkpoint(root, Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("reject an unsupported CLIP checkpoint");
    format!("{error:#}")
}

#[test]
fn clip_vision_normalizes_only_the_class_row_and_projects_with_original_weights() {
    let shape = [2, CHANNELS, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product())
        .map(|i| ((i * 13 + 19) % 31) as f32 * 0.079 - 0.9)
        .collect();
    let input = Tensor::from_f32(&shape, &pixels).unwrap();
    for (projected, paired, chinese) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (false, false, true),
    ] {
        let root = tempfile::tempdir().unwrap();
        let mut w = fixture();
        w.remove("classifier.weight").unwrap();
        w.remove("classifier.bias").unwrap();
        let mut cfg = config()["vision_config"].clone();
        if paired {
            cfg["projection_dim"] = json!(2);
            cfg = json!({
                "model_type":"clip", "architectures":["CLIPModel"], "vision_config":cfg,
                "vision_config_dict":null, "text_config":{"model_type":"clip_text_model"},
                "torch_dtype":"float32", "projection_dim":PROJECTION
            });
        } else {
            let architecture = if projected {
                "CLIPVisionModelWithProjection"
            } else if chinese {
                cfg["model_type"] = json!("chinese_clip_vision_model");
                cfg["dropout"] = json!(0.1);
                "ChineseCLIPVisionModel"
            } else {
                "CLIPVisionModel"
            };
            cfg["architectures"] = json!([architecture]);
            cfg["dtype"] = json!("float32");
            cfg["projection_dim"] = json!(PROJECTION);
        }
        let key = "visual_projection.weight";
        if projected {
            w.insert(
                key.into(),
                SourceTensor {
                    shape: vec![PROJECTION, HIDDEN],
                    values: (0..PROJECTION * HIDDEN)
                        .map(|i| ((i * 11 + 3) % 29) as f32 * 0.048 - 0.63)
                        .collect(),
                },
            );
        }
        let disk = |name: &str| {
            if name == key {
                Some(key.to_owned())
            } else {
                source_name(name).map(|s| {
                    if projected {
                        s
                    } else {
                        s.strip_prefix("vision_model.").unwrap().to_owned()
                    }
                })
            }
        };
        let extra = [("text_model.sample.weight", &[1][..], &[0.2][..])];
        write_mapped_checkpoint(
            root.path(),
            &w,
            &cfg,
            disk,
            if paired { &extra } else { &[] },
        );
        let imported = import_clip_vision_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.image_size, IMAGE);
        assert_eq!(imported.projected_width, projected.then_some(PROJECTION));
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        assert!(imported.weights.named_initializer(extra[0].0).is_none());
        let file = fs::read(root.path().join("model.safetensors")).unwrap();
        let body = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..body]).unwrap();
        for (role, data) in &w {
            let name = disk(role).unwrap();
            let bound = imported.weights.named_initializer(&name).unwrap();
            let (_, offset, len) = imported
                .weights
                .external_mmap_provenance(bound.weight())
                .unwrap();
            assert_eq!(bound.weight().dims(), data.shape);
            assert_eq!(
                (offset, len),
                (
                    body + header[&name]["data_offsets"][0].as_u64().unwrap() as usize,
                    data.values.len() * 4,
                )
            );
        }
        let rows: Vec<_> = pixels
            .chunks_exact(CHANNELS * IMAGE * IMAGE)
            .map(|p| reference_tokens(&w, p))
            .collect();
        let hidden: Vec<_> = rows.iter().flatten().flatten().copied().collect();
        let pooled: Vec<_> = rows
            .iter()
            .flat_map(|x| {
                let cls = norm(&w, "post_norm", &x[0], EPSILON);
                if projected {
                    w[key]
                        .values
                        .chunks_exact(HIDDEN)
                        .map(|w| w.iter().zip(&cls).map(|(a, b)| a * b).sum())
                        .collect()
                } else {
                    cls
                }
            })
            .collect();
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .execution_provider(crate::cpu_for_test(opt))
                .build()
                .unwrap();
            assert_eq!(
                session
                    .outputs()
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect::<Vec<_>>(),
                if projected {
                    ["image_embeds", "last_hidden_state"]
                } else {
                    ["last_hidden_state", "pooler_output"]
                }
            );
            let actual = session.run(&[("pixel_values", &input)]).unwrap();
            if projected {
                assert_eq!(actual[0].shape, [2, PROJECTION]);
                assert_eq!(actual[1].shape, [2, ROWS, HIDDEN]);
            } else {
                assert_eq!(actual[0].shape, [2, ROWS, HIDDEN]);
                assert_eq!(actual[1].shape, [2, HIDDEN]);
            }
            for (tensor, expected) in actual.iter().zip(if projected {
                [&pooled, &hidden]
            } else {
                [&hidden, &pooled]
            }) {
                let values = tensor.to_vec_f32();
                assert_eq!(values.len(), expected.len());
                for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-5,
                        "{opt} position {i}: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn chinese_clip_vision_rejects_paired_architecture() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config()["vision_config"].clone();
    cfg["model_type"] = json!("chinese_clip_vision_model");
    cfg["architectures"] = json!(["ChineseCLIPModel"]);
    cfg["dtype"] = json!("float32");
    fs::write(root.path().join("config.json"), cfg.to_string()).unwrap();
    let Err(err) =
        import_clip_vision_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("standalone ChineseCLIP route accepted a paired architecture");
    };
    assert!(format!("{err:#}").contains("requires ChineseCLIPVisionModel"));
}

#[test]
fn clip_vision_rejects_missing_original_cls_norm() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config()["vision_config"].clone();
    cfg["architectures"] = json!(["CLIPVisionModel"]);
    cfg["dtype"] = json!("float32");
    let w = fixture();
    write_mapped_checkpoint(
        root.path(),
        &w,
        &cfg,
        |name| {
            (!name.starts_with("classifier.") && name != "post_norm.weight")
                .then(|| source_name(name).unwrap())
        },
        &[],
    );
    let Err(err) =
        import_clip_vision_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("CLS pooling must bind the original normalization");
    };
    assert!(format!("{err:#}").contains("post_layernorm.weight"));
}

#[test]
fn clip_classifier_rejects_joint_feature_and_other_nonmatching_profiles() {
    let root = tempfile::tempdir().unwrap();
    let w = fixture();
    let cfg = config();
    let mut invalid = cfg.clone();
    invalid["architectures"] = json!(["CLIPModel"]);
    write_mapped_checkpoint(root.path(), &w, &invalid, source_name, &[]);
    assert!(classification_error(root.path()).contains("Use import_clip_checkpoint"));

    invalid = cfg.clone();
    invalid["dtype"] = json!("float16");
    write_mapped_checkpoint(root.path(), &w, &invalid, source_name, &[]);
    assert!(classification_error(root.path()).contains("float32 storage and compute only"));

    let mut positions: Vec<_> = (0..ROWS as i64).collect();
    positions.swap(1, 2);
    write_mapped_checkpoint_with_positions(
        root.path(),
        &w,
        &cfg,
        source_name,
        &[],
        Some((POSITION_IDS, &positions)),
    );
    assert!(classification_error(root.path()).contains("not the canonical sequence"));

    let error =
        import_image_feature_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("classifier route must not advertise features");
    assert!(format!("{error:#}").contains("only exposes logits"));
}

#[test]
fn nested_tower_preserves_original_names_and_requires_explicit_siblings() {
    use nxrt_loader::{InspectedSafeTensors, SafeTensorsLayout};
    use onnx_transformers_importer::bind_nested_clip_vision;
    let root = tempfile::tempdir().unwrap();
    let mut w = fixture();
    w.remove("classifier.weight").unwrap();
    w.remove("classifier.bias").unwrap();
    let mut cfg = config()["vision_config"].clone();
    cfg["eos_token_id"] = Value::Null;
    cfg["typical_p"] = json!(1.0);
    cfg["tf_legacy_loss"] = json!(false);
    let projection = vec![0.25; HIDDEN * PROJECTION];
    write_mapped_checkpoint(
        root.path(),
        &w,
        &cfg,
        |key| source_name(key).map(|k| format!("vision_model.{k}")),
        &[
            (
                "visual_projection.weight",
                &[PROJECTION, HIDDEN],
                &projection,
            ),
            ("head.weight", &[1], &[0.1]),
        ],
    );
    let source = InspectedSafeTensors::inspect(
        root.path(),
        SafeTensorsLayout::Single("model.safetensors"),
        1,
        1 << 20,
    )
    .unwrap()
    .admit(Arc::new(Admission))
    .unwrap();
    let bind =
        |keys: &[&str]| bind_nested_clip_vision(&cfg, DataType::Float32, PROJECTION, &source, keys);
    assert!(bind(&[]).is_err());
    assert!(bind(&["head.weight", "missing"]).is_err());
    let tower = bind(&["head.weight"]).unwrap();
    let graph = tower.build(ImportOptions::default().graph_limits).unwrap();
    assert_eq!(graph.outputs().len(), 2);
    assert!(graph.values().values().any(|v| v.name.as_deref()
        == Some("vision_model.vision_model.embeddings.patch_embedding.weight")));
    assert!(
        !graph
            .values()
            .values()
            .any(|v| v.name.as_deref() == Some("head.weight"))
    );
}
