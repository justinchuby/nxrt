use super::{
    Admission, HIDDEN, LAYERS, Weights, clip_text, linear, norm, reference_blocks_with_layout,
    siglip_classifier, siglip_joint, siglip_text, tanh_gelu, write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, SiglipVisionInput, import_siglip_checkpoint,
    import_siglip2_image_classification_checkpoint, import_siglip2_vision_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const PATCH: &str = "vision_model.embeddings.patch_embedding";
const POSITIONS: &str = "vision_model.embeddings.position_embedding.weight";
const PATCH_WIDTH: usize = 12;
const EPS: f32 = 1e-6;
const GRID_ROWS: usize = 9;
const TOKENS: usize = 6;

fn config(paired: bool, head: bool) -> Value {
    let mut v = siglip_classifier::config(head)["vision_config"].clone();
    v.as_object_mut().unwrap().remove("image_size");
    v["num_patches"] = json!(GRID_ROWS);
    v["model_type"] = json!("siglip2_vision_model");
    if paired {
        json!({
            "model_type":"siglip2", "architectures":["Siglip2Model"], "dtype":"float32",
            "text_config":{"model_type":"siglip2_text_model"}, "vision_config":v
        })
    } else {
        v["architectures"] = json!(["Siglip2VisionModel"]);
        v["dtype"] = json!("float32");
        v
    }
}

fn fixture(head: bool) -> Weights {
    let mut w = siglip_classifier::fixture(head);
    let patch = w.get_mut(&format!("{PATCH}.weight")).unwrap();
    patch.shape = vec![HIDDEN, PATCH_WIDTH];
    let pos = w.get_mut(POSITIONS).unwrap();
    pos.shape = vec![GRID_ROWS, HIDDEN];
    pos.values = (0..GRID_ROWS * HIDDEN)
        .map(|i| ((i * 13 + 19) % 31) as f32 * 0.063 - 0.92)
        .collect();
    w
}

fn write(root: &Path, w: &Weights, config: &Value, paired: bool) {
    let extras: &[(&str, &[usize], &[f32])] = if paired {
        &[
            ("logit_scale", &[1], &[1.7]),
            ("logit_bias", &[1], &[-0.2]),
            ("text_model.head.bias", &[1], &[0.3]),
        ]
    } else {
        &[]
    };
    write_mapped_checkpoint(
        root,
        w,
        config,
        |key| {
            if key.starts_with("classifier.") {
                return None;
            }
            let name = siglip_classifier::source_name(key);
            Some(if paired {
                name
            } else {
                name.strip_prefix("vision_model.").unwrap().into()
            })
        },
        extras,
    );
}

fn reference(w: &Weights, pixels: &[f32], shape: [usize; 2], keep: &[i64]) -> Vec<Vec<f32>> {
    let weights = |extent| match extent {
        1 => &[[2. / 7., 3. / 7., 2. / 7.]][..],
        2 => &[[0.625, 0.375, 0.], [0., 0.375, 0.625]],
        4 => &[
            [1., 0., 0.],
            [0.375, 0.625, 0.],
            [0., 0.625, 0.375],
            [0., 0., 1.],
        ],
        _ => panic!("missing independently calculated resize coefficients for {extent}"),
    };
    let [height, width] = shape;
    let rows = weights(height);
    let cols = weights(width);
    let positions = &w[POSITIONS].values;
    let patches = pixels
        .chunks_exact(PATCH_WIDTH)
        .enumerate()
        .map(|(i, patch)| {
            let index = if i < height * width { i } else { 0 };
            let wy = rows[index / width];
            let wx = cols[index % width];
            let mut feature = linear(w, PATCH, patch);
            for (c, x) in feature.iter_mut().enumerate() {
                *x += wy
                    .into_iter()
                    .enumerate()
                    .flat_map(|(y, a)| {
                        wx.into_iter()
                            .enumerate()
                            .map(move |(x, b)| a * b * positions[(y * 3 + x) * HIDDEN + c])
                    })
                    .sum::<f32>();
            }
            feature
        })
        .collect();
    reference_blocks_with_layout(
        w,
        patches,
        keep,
        EPS,
        0..LAYERS,
        (tanh_gelu, |_, _, _| 0.),
        true,
    )
    .iter()
    .map(|row| norm(w, "vision_model.post_layernorm", row, EPS))
    .collect()
}

#[test]
fn naflex_vision_resizes_each_grid_antialiased_and_masks_pooling() {
    let shapes = [[1, 4], [2, 2]];
    let mask = [[1, 1, 0, 1, 0, 0], [1, 1, 1, 1, 0, 0]];
    let pixels: Vec<_> = (0..2 * TOKENS * PATCH_WIDTH)
        .map(|i| (((i * 11) % 31) as f32 * 0.08 - 0.9) * (1 + i / PATCH_WIDTH % 4) as f32)
        .collect();
    let grids = Tensor::from_i64(
        &[2, 2],
        &shapes
            .as_flattened()
            .iter()
            .map(|&x| x as i64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    for (paired, head) in [(true, true), (false, false)] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(head);
        write(root.path(), &w, &config(paired, head), paired);
        let imported = import_siglip2_vision_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(
            (
                imported.patch_size,
                imported.position_grid_side,
                imported.hidden_size
            ),
            (2, 3, HIDDEN)
        );
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        let file = fs::read(root.path().join("model.safetensors")).unwrap();
        let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..start]).unwrap();
        for key in [POSITIONS, &format!("{PATCH}.weight")] {
            let key = if paired {
                key
            } else {
                key.strip_prefix("vision_model.").unwrap()
            };
            let weight = imported.weights.named_initializer(key).unwrap();
            let (_, offset, len) = imported
                .weights
                .external_mmap_provenance(weight.weight())
                .unwrap();
            let range = &header[key]["data_offsets"];
            let from = start + range[0].as_u64().unwrap() as usize;
            let to = start + range[1].as_u64().unwrap() as usize;
            assert_eq!((offset, len), (from, to - from));
            assert_eq!(
                imported.weights.bytes(weight.weight()).unwrap(),
                &file[from..to]
            );
        }
        let rows: Vec<_> = pixels
            .chunks_exact(TOKENS * PATCH_WIDTH)
            .zip(shapes)
            .zip(mask)
            .map(|((img, shape), mask)| reference(&w, img, shape, &mask))
            .collect();
        let pooled: Vec<_> = if head {
            rows.iter()
                .zip(mask)
                .flat_map(|(tokens, mask)| {
                    siglip_classifier::reference_probe_with_mask(&w, tokens, &mask)
                })
                .collect()
        } else {
            Vec::new()
        };
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            let ports = session
                .outputs()
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>();
            assert_eq!(
                ports,
                if head {
                    &["last_hidden_state", "pooler_output"][..]
                } else {
                    &["last_hidden_state"]
                }
            );
            for count in [TOKENS, 4] {
                let input: Vec<_> = pixels
                    .chunks_exact(TOKENS * PATCH_WIDTH)
                    .flat_map(|img| img[..count * PATCH_WIDTH].iter().copied())
                    .collect();
                let keep: Vec<_> = mask
                    .iter()
                    .flat_map(|row| row[..count].iter().copied())
                    .collect();
                let hidden: Vec<_> = rows
                    .iter()
                    .flat_map(|row| row[..count].iter().flatten().copied())
                    .collect();
                let input = Tensor::from_f32(&[2, count, PATCH_WIDTH], &input).unwrap();
                let keep = Tensor::from_i64(&[2, count], &keep).unwrap();
                let actual = session
                    .run(&[
                        ("pixel_values", &input),
                        ("pixel_attention_mask", &keep),
                        ("spatial_shapes", &grids),
                    ])
                    .unwrap();
                assert_eq!(actual[0].shape, [2, count, HIDDEN]);
                if head {
                    assert_eq!(actual[1].shape, [2, HIDDEN]);
                }
                for (tensor, expected) in actual.iter().zip([&hidden, &pooled]) {
                    let values = tensor.to_vec_f32();
                    assert_eq!(values.len(), expected.len());
                    for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
                        assert!(
                            (a - b).abs() < 5e-4,
                            "{paired} {opt} {count} {i}: Native={a} scalar={b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn naflex_vision_rejects_non_square_position_table_geometry() {
    let root = tempfile::tempdir().unwrap();
    let mut config = config(false, false);
    config["num_patches"] = json!(5);
    fs::write(root.path().join("config.json"), config.to_string()).unwrap();
    let Err(err) = import_siglip2_vision_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    ) else {
        panic!("NaFlex must not infer a base grid with a truncated position table");
    };
    assert!(
        format!("{err:#}").contains("square position table"),
        "{err:#}"
    );
}

#[test]
fn naflex_joint_scores_masked_grids_against_an_independent_text_batch() {
    let root = tempfile::tempdir().unwrap();
    let text = siglip_text::fixture(HIDDEN);
    let vision = fixture(true);
    let mut config = config(true, true);
    let mut text_config = siglip_text::config(false);
    text_config["architectures"] = Value::Null;
    text_config["model_type"] = json!("siglip2_text_model");
    config["text_config"] = text_config;
    let scale = 0.9f32;
    let bias = -0.83;
    siglip_joint::write(
        root.path(),
        &text,
        &vision,
        &config,
        &[
            ("logit_scale", &[1], &[scale]),
            ("logit_bias", &[1], &[bias]),
        ],
    );
    let model =
        import_siglip_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        model.vision_input,
        SiglipVisionInput::PackedPatches {
            patch_size: 2,
            position_grid_side: 3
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
    assert_eq!(model.projected_width, HIDDEN);
    for (name, value) in [("logit_scale", scale), ("logit_bias", bias)] {
        let initializer = model.weights.named_initializer(name).unwrap();
        assert_eq!(initializer.weight().dims(), [1]);
        assert_eq!(
            model.weights.bytes(initializer.weight()).unwrap(),
            value.to_le_bytes()
        );
    }

    let ids = [[9, 3, 5, 0, 0], [1, 5, 9, 3, 8], [2, 4, 8, 1, 5]];
    let keep = [[1, 1, 1, 0, 0], [1, 0, 1, 1, 1], [1, 1, 1, 1, 0]];
    let shapes = [[1, 4], [2, 2]];
    let masks = [[1, 0, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0]];
    let pixels: Vec<_> = (0..2 * TOKENS * PATCH_WIDTH)
        .map(|i| ((i * 11) % 31) as f32 * 0.08 - 0.9)
        .collect();
    let normalize = |mut row: Vec<f32>| {
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        row.iter_mut().for_each(|x| *x /= norm);
        row
    };
    let texts: Vec<_> = ids
        .iter()
        .zip(keep)
        .map(|(ids, keep)| {
            let rows = clip_text::reference_with_attention(&text, ids, &keep, false, tanh_gelu);
            normalize(linear(&text, "head", rows.last().unwrap()))
        })
        .collect();
    let images: Vec<_> = pixels
        .chunks_exact(TOKENS * PATCH_WIDTH)
        .zip(shapes)
        .zip(masks)
        .map(|((img, shape), mask)| {
            let rows = reference(&vision, img, shape, &mask);
            normalize(siglip_classifier::reference_probe_with_mask(
                &vision, &rows, &mask,
            ))
        })
        .collect();
    let mut per_text = Vec::new();
    let mut per_image = vec![0.; images.len() * texts.len()];
    for (t, text) in texts.iter().enumerate() {
        for (i, image) in images.iter().enumerate() {
            let score =
                text.iter().zip(image).map(|(a, b)| a * b).sum::<f32>() * scale.exp() + bias;
            per_text.push(score);
            per_image[i * texts.len() + t] = score;
        }
    }
    let expected = [
        per_image,
        per_text,
        texts.into_iter().flatten().collect(),
        images.into_iter().flatten().collect(),
    ];
    let ids = Tensor::from_i64(&[3, 5], ids.as_flattened()).unwrap();
    let keep = Tensor::from_i64(&[3, 5], keep.as_flattened()).unwrap();
    let pixels = Tensor::from_f32(&[2, TOKENS, PATCH_WIDTH], &pixels).unwrap();
    let masks = Tensor::from_i64(&[2, TOKENS], masks.as_flattened()).unwrap();
    let shapes = Tensor::from_i64(&[2, 2], &[1, 4, 2, 2]).unwrap();
    for opt in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(model.graph.clone(), model.weights.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", opt)
            .build()
            .unwrap();
        assert_eq!(
            session
                .outputs()
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>(),
            [
                "logits_per_image",
                "logits_per_text",
                "text_embeds",
                "image_embeds"
            ]
        );
        let outputs = session
            .run(&[
                ("input_ids", &ids),
                ("attention_mask", &keep),
                ("pixel_values", &pixels),
                ("pixel_attention_mask", &masks),
                ("spatial_shapes", &shapes),
            ])
            .unwrap();
        for ((tensor, shape), expected) in outputs
            .iter()
            .zip([[2, 3], [3, 2], [3, HIDDEN], [2, HIDDEN]])
            .zip(&expected)
        {
            assert_eq!(tensor.shape, shape);
            let values = tensor.to_vec_f32();
            assert_eq!(values.len(), expected.len());
            for (i, (&a, &b)) in values.iter().zip(expected).enumerate() {
                assert!((a - b).abs() < 5e-4, "{opt} [{i}]: Native={a} scalar={b}");
            }
        }
    }
}

#[test]
fn naflex_joint_requires_the_learned_probe_pooler() {
    let root = tempfile::tempdir().unwrap();
    fs::write(
        root.path().join("config.json"),
        config(true, false).to_string(),
    )
    .unwrap();
    let Err(err) =
        import_siglip_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("paired NaFlex scoring cannot substitute arbitrary pooling");
    };
    assert!(format!("{err:#}").contains("vision_use_head"), "{err:#}");
    assert!(
        format!("{err:#}").contains("import_siglip2_vision_checkpoint"),
        "{err:#}"
    );
}

fn classifier_config(head: bool, labels: usize) -> Value {
    let mut config = config(true, head);
    config["architectures"] = json!(["Siglip2ForImageClassification"]);
    config["num_labels"] = json!(labels);
    config.as_object_mut().unwrap().remove("text_config");
    config
}

#[test]
fn naflex_classifier_averages_visible_rows_and_leaves_probe_weights_unused() {
    let shapes = [[1, 4], [2, 2]];
    let masks = [[1, 0, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0]];
    let pixels: Vec<_> = (0..2 * TOKENS * PATCH_WIDTH)
        .map(|i| ((i * 11) % 31) as f32 * 0.08 - 0.9)
        .collect();
    let input = Tensor::from_f32(&[2, TOKENS, PATCH_WIDTH], &pixels).unwrap();
    let keep = Tensor::from_i64(&[2, TOKENS], masks.as_flattened()).unwrap();
    let grids = Tensor::from_i64(&[2, 2], &[1, 4, 2, 2]).unwrap();
    for (head, labels) in [(true, 3), (false, 0)] {
        let root = tempfile::tempdir().unwrap();
        let mut weights = fixture(head);
        if labels == 0 {
            weights.retain(|name, _| !name.starts_with("classifier."));
        }
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &classifier_config(head, labels),
            |name| Some(siglip_classifier::source_name(name)),
            &[],
        );
        let model = import_siglip2_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(
            (model.patch_size, model.position_grid_side, model.num_labels),
            (2, 3, labels)
        );
        assert_eq!(model.graph.opset_import(""), Some(29));
        assert!(model.graph.nodes().values().all(|n| n.is_default_domain()));
        for name in weights
            .keys()
            .filter(|name| name.starts_with("vision_model.head."))
        {
            assert!(model.weights.named_initializer(name).is_none(), "{name}");
        }
        if labels > 0 {
            for name in ["classifier.weight", "classifier.bias"] {
                let initializer = model.weights.named_initializer(name).unwrap();
                assert!(
                    model
                        .weights
                        .external_mmap_provenance(initializer.weight())
                        .is_some()
                );
            }
        }
        let expected: Vec<_> = pixels
            .chunks_exact(TOKENS * PATCH_WIDTH)
            .zip(shapes)
            .zip(masks)
            .flat_map(|((pixels, shape), mask)| {
                let rows = reference(&weights, pixels, shape, &mask);
                let count = mask.iter().sum::<i64>() as f32;
                let pooled: Vec<_> = (0..HIDDEN)
                    .map(|i| {
                        rows.iter()
                            .zip(mask)
                            .filter(|(_, keep)| *keep == 1)
                            .map(|(row, _)| row[i])
                            .sum::<f32>()
                            / count
                    })
                    .collect();
                if labels == 0 {
                    pooled
                } else {
                    linear(&weights, "classifier", &pooled)
                }
            })
            .collect();
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(model.graph.clone(), model.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            let outputs = session
                .run(&[
                    ("pixel_values", &input),
                    ("pixel_attention_mask", &keep),
                    ("spatial_shapes", &grids),
                ])
                .unwrap();
            let [logits] = outputs.as_slice() else {
                panic!("expected only logits")
            };
            assert_eq!(session.outputs()[0].name, "logits");
            assert_eq!(logits.shape, [2, if labels == 0 { HIDDEN } else { labels }]);
            let values = logits.to_vec_f32();
            assert_eq!(values.len(), expected.len());
            for (i, (&a, &b)) in values.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() < 5e-4,
                    "{labels} {opt} {i}: Native={a} scalar={b}"
                );
            }
        }
    }
}

#[test]
fn naflex_classifier_rejects_unexpected_classifier_and_missing_declared_probe() {
    let root = tempfile::tempdir().unwrap();
    let weights = fixture(false);
    for (head, labels, expected) in [
        (false, 0, "classifier."),
        (true, 3, "vision_model.head.probe"),
    ] {
        write_mapped_checkpoint(
            root.path(),
            &weights,
            &classifier_config(head, labels),
            |name| Some(siglip_classifier::source_name(name)),
            &[],
        );
        let Err(err) = import_siglip2_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        ) else {
            panic!("inconsistent original classifier layout must fail");
        };
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
}
