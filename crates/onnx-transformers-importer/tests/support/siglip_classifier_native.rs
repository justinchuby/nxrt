use super::{
    Admission, HEADS, HIDDEN, INTERMEDIATE, LAYERS, SourceTensor, Weights, linear, norm,
    reference_blocks_with_layout, tanh_gelu, weights, write_mapped_checkpoint,
};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_image_classification_checkpoint, import_image_feature_checkpoint,
    import_siglip_vision_checkpoint,
};
use serde_json::{Value, json};
use std::sync::Arc;

const IMAGE: usize = 5;
const PATCH: usize = 2;
const GRID: usize = IMAGE / PATCH;
const ROWS: usize = GRID * GRID;
const LABELS: usize = 3;
const EPSILON: f32 = 1e-6;
const PATCH_ROLE: &str = "vision_model.embeddings.patch_embedding";
const POSITION_KEY: &str = "vision_model.embeddings.position_embedding.weight";
const POST_NORM: &str = "vision_model.post_layernorm";
const PROBE_KEY: &str = "vision_model.head.probe";

pub(super) fn config(head: bool) -> Value {
    let mut vision = json!({
        "model_type":"siglip_vision_model", "image_size":IMAGE, "patch_size":PATCH,
        "hidden_size":HIDDEN, "intermediate_size":INTERMEDIATE,
        "num_hidden_layers":LAYERS, "num_attention_heads":HEADS, "attention_dropout":0.2
    });
    if !head {
        vision["vision_use_head"] = json!(false);
    }
    json!({
        "model_type":"siglip", "architectures":["SiglipForImageClassification"], "dtype":"float32",
        "vision_config":vision, "text_config":{"model_type":"siglip_text_model"},
        "id2label":{"0":"a","1":"b","2":"c"}
    })
}

pub(super) fn fixture(head: bool) -> Weights {
    let mut w = weights();
    w.retain(|name, _| name.starts_with("encoder.layer."));
    let mut add = |name: &str, shape: &[usize], seed: usize| {
        let values = (0..shape.iter().product())
            .map(|i| ((i * 13 + seed * 5) % 29) as f32 * 0.045 - 0.6)
            .collect();
        w.insert(
            name.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    add(
        &format!("{PATCH_ROLE}.weight"),
        &[HIDDEN, 3, PATCH, PATCH],
        3,
    );
    add(&format!("{PATCH_ROLE}.bias"), &[HIDDEN], 4);
    add(POSITION_KEY, &[ROWS, HIDDEN], 5);
    add(&format!("{POST_NORM}.weight"), &[HIDDEN], 6);
    add(&format!("{POST_NORM}.bias"), &[HIDDEN], 7);
    add("classifier.weight", &[LABELS, HIDDEN], 8);
    add("classifier.bias", &[LABELS], 9);
    if head {
        for (role, shape) in [
            ("probe", &[1, 1, HIDDEN][..]),
            ("attention.in_proj_weight", &[3 * HIDDEN, HIDDEN]),
            ("attention.in_proj_bias", &[3 * HIDDEN]),
            ("attention.out_proj.weight", &[HIDDEN, HIDDEN]),
            ("attention.out_proj.bias", &[HIDDEN]),
            ("layernorm.weight", &[HIDDEN]),
            ("layernorm.bias", &[HIDDEN]),
            ("mlp.fc1.weight", &[INTERMEDIATE, HIDDEN]),
            ("mlp.fc1.bias", &[INTERMEDIATE]),
            ("mlp.fc2.weight", &[HIDDEN, INTERMEDIATE]),
            ("mlp.fc2.bias", &[HIDDEN]),
        ] {
            add(&format!("vision_model.head.{role}"), shape, 10);
        }
    }
    w
}

pub(super) fn source_name(name: &str) -> String {
    if !name.starts_with("encoder.layer.") {
        return name.to_owned();
    }
    name.replace("encoder.layer.", "vision_model.encoder.layers.")
        .replace(".attention.self.query.", ".self_attn.q_proj.")
        .replace(".attention.self.key.", ".self_attn.k_proj.")
        .replace(".attention.self.value.", ".self_attn.v_proj.")
        .replace(".attention.output.dense.", ".self_attn.out_proj.")
        .replace(".attention.output.LayerNorm.", ".layer_norm1.")
        .replace(".output.LayerNorm.", ".layer_norm2.")
        .replace(".intermediate.dense.", ".mlp.fc1.")
        .replace(".output.dense.", ".mlp.fc2.")
}

pub(super) fn reference_tokens(w: &Weights, pixels: &[f32]) -> Vec<Vec<f32>> {
    let mut tokens = Vec::new();
    for y in 0..GRID {
        for x in 0..GRID {
            let mut patch = Vec::new();
            for c in 0..3 {
                for dy in 0..PATCH {
                    for dx in 0..PATCH {
                        patch.push(pixels[(c * IMAGE + y * PATCH + dy) * IMAGE + x * PATCH + dx]);
                    }
                }
            }
            let position = (y * GRID + x) * HIDDEN;
            tokens.push(
                linear(w, PATCH_ROLE, &patch)
                    .into_iter()
                    .zip(&w[POSITION_KEY].values[position..position + HIDDEN])
                    .map(|(value, pos)| value + pos)
                    .collect(),
            );
        }
    }
    reference_blocks_with_layout(
        w,
        tokens,
        &[1; ROWS],
        EPSILON,
        0..LAYERS,
        (tanh_gelu, |_, _, _| 0.),
        true,
    )
    .iter()
    .map(|token| norm(w, POST_NORM, token, EPSILON))
    .collect()
}

fn reference(w: &Weights, pixels: &[f32]) -> Vec<f32> {
    let tokens = reference_tokens(w, pixels);
    let mut pooled = [0.; HIDDEN];
    for token in tokens {
        for (mean, channel) in pooled.iter_mut().zip(token) {
            *mean += channel / ROWS as f32;
        }
    }
    linear(w, "classifier", &pooled)
}

pub(super) fn reference_probe(w: &Weights, tokens: &[Vec<f32>]) -> Vec<f32> {
    reference_probe_with_mask(w, tokens, &vec![1; tokens.len()])
}

pub(super) fn reference_probe_with_mask(
    w: &Weights,
    tokens: &[Vec<f32>],
    keep: &[i64],
) -> Vec<f32> {
    let matrix = &w["vision_model.head.attention.in_proj_weight"].values;
    let bias = &w["vision_model.head.attention.in_proj_bias"].values;
    let projection = |x: &[f32], block: usize| {
        let start = block * HIDDEN;
        (start..start + HIDDEN)
            .map(|row| {
                matrix[row * HIDDEN..(row + 1) * HIDDEN]
                    .iter()
                    .zip(x)
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    + bias[row]
            })
            .collect::<Vec<_>>()
    };
    let q = projection(&w[PROBE_KEY].values, 0);
    let keys: Vec<_> = tokens.iter().map(|x| projection(x, 1)).collect();
    let values: Vec<_> = tokens.iter().map(|x| projection(x, 2)).collect();
    let width = HIDDEN / HEADS;
    let mut context = [0.; HIDDEN];
    for (head, result) in context.chunks_exact_mut(width).enumerate() {
        let start = head * width;
        let span = start..start + width;
        let scores: Vec<_> = keys
            .iter()
            .zip(keep)
            .map(|(key, &keep)| {
                if keep == 0 {
                    return f32::NEG_INFINITY;
                }
                span.clone().map(|lane| q[lane] * key[lane]).sum::<f32>() / (width as f32).sqrt()
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let p: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f32 = p.iter().sum();
        for (lane, out) in span.zip(result) {
            *out = values
                .iter()
                .zip(&p)
                .map(|(v, p)| v[lane] * (p / sum))
                .sum();
        }
    }
    let residual = linear(w, "vision_model.head.attention.out_proj", &context);
    let input = norm(w, "vision_model.head.layernorm", &residual, EPSILON);
    let intermediate: Vec<_> = linear(w, "vision_model.head.mlp.fc1", &input)
        .into_iter()
        .map(tanh_gelu)
        .collect();
    let update = linear(w, "vision_model.head.mlp.fc2", &intermediate);
    residual
        .into_iter()
        .zip(update)
        .map(|(a, b)| a + b)
        .collect()
}

fn write_vision(root: &std::path::Path, w: &Weights, paired: bool, head: bool) {
    let classifier = config(head);
    let vision = classifier["vision_config"].clone();
    let config = if paired {
        json!({
            "model_type":"siglip", "architectures":["SiglipModel"], "dtype":"float32",
            "vision_config":vision, "text_config":{"model_type":"siglip_text_model"}
        })
    } else {
        let mut vision = vision;
        vision["architectures"] = json!(["SiglipVisionModel"]);
        vision["dtype"] = json!("float32");
        vision
    };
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
        &config,
        |key| {
            if key.starts_with("classifier.") {
                return None;
            }
            let name = source_name(key);
            Some(if paired {
                name
            } else {
                name.strip_prefix("vision_model.").unwrap().into()
            })
        },
        extras,
    );
}

#[test]
fn siglip_vision_matches_original_probe_pooling_and_optional_output() {
    let shape = [2, 3, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product::<usize>())
        .map(|i| {
            if i % IMAGE >= GRID * PATCH || i / IMAGE % IMAGE >= GRID * PATCH {
                -900.
            } else {
                ((i * 11) % 31) as f32 * 0.08 - 0.9
            }
        })
        .collect();
    let input = Tensor::from_f32(&shape, &pixels).unwrap();
    for (paired, head) in [(true, true), (false, true), (false, false)] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(head);
        write_vision(root.path(), &w, paired, head);
        let imported = import_siglip_vision_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!((imported.image_size, imported.hidden_size), (IMAGE, HIDDEN));
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        assert!(imported.weights.named_initializer("logit_bias").is_none());
        if head {
            let file = std::fs::read(root.path().join("model.safetensors")).unwrap();
            let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
            let header: Value = serde_json::from_slice(&file[8..start]).unwrap();
            for role in [
                "probe",
                "attention.in_proj_weight",
                "attention.in_proj_bias",
            ] {
                let prefix = if paired { "vision_model." } else { "" };
                let name = format!("{prefix}head.{role}");
                let bound = imported.weights.named_initializer(&name).unwrap();
                let (_, offset, len) = imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .unwrap();
                let (from, to) = (
                    start + header[&name]["data_offsets"][0].as_u64().unwrap() as usize,
                    start + header[&name]["data_offsets"][1].as_u64().unwrap() as usize,
                );
                assert_eq!((offset, len), (from, to - from));
                assert_eq!(
                    imported.weights.bytes(bound.weight()).unwrap(),
                    &file[from..to]
                );
            }
        }
        let rows: Vec<_> = pixels
            .chunks_exact(3 * IMAGE * IMAGE)
            .map(|image| reference_tokens(&w, image))
            .collect();
        let mut expected = vec![rows.iter().flatten().flatten().copied().collect::<Vec<_>>()];
        if head {
            expected.push(rows.iter().flat_map(|x| reference_probe(&w, x)).collect());
        }
        for opt in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", opt)
                .build()
                .unwrap();
            let outputs = session
                .outputs()
                .iter()
                .map(|p| p.name.as_str())
                .collect::<Vec<_>>();
            assert_eq!(
                outputs,
                if head {
                    &["last_hidden_state", "pooler_output"][..]
                } else {
                    &["last_hidden_state"]
                }
            );
            let actual = session.run(&[("pixel_values", &input)]).unwrap();
            assert_eq!(actual[0].shape, [2, ROWS, HIDDEN]);
            if head {
                assert_eq!(actual[1].shape, [2, HIDDEN]);
            }
            for (tensor, reference) in actual.iter().zip(&expected) {
                let values = tensor.to_vec_f32();
                assert_eq!(values.len(), reference.len());
                for (i, (&a, &b)) in values.iter().zip(reference).enumerate() {
                    assert!(
                        (a - b).abs() < 5e-4,
                        "{paired} {head} {opt} element {i}: Native={a} scalar={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn siglip_vision_rejects_mismatched_pooler_declaration() {
    let root = tempfile::tempdir().unwrap();
    let w = fixture(true);
    write_vision(root.path(), &w, false, false);
    let Err(err) =
        import_siglip_vision_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("head weights cannot be silently ignored when vision_use_head is false");
    };
    assert!(
        format!("{err:#}").contains("unexpected SigLIP vision tensor \"head."),
        "{err:#}"
    );
}

#[test]
fn siglip_classifier_matches_patch_position_and_final_mean_oracle() {
    let shape = [1, 3, IMAGE, IMAGE];
    let pixels: Vec<_> = (0..shape.iter().product::<usize>())
        .map(|i| {
            if i % IMAGE >= GRID * PATCH || i / IMAGE % IMAGE >= GRID * PATCH {
                300.0
            } else {
                ((i * 11) % 31) as f32 * 0.08 - 0.9
            }
        })
        .collect();
    let input = Tensor::from_f32(&shape, &pixels).unwrap();
    for head in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let w = fixture(head);
        write_mapped_checkpoint(
            root.path(),
            &w,
            &config(head),
            |n| Some(source_name(n)),
            &[],
        );
        let file = std::fs::read(root.path().join("model.safetensors")).unwrap();
        let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..start]).unwrap();
        let imported = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.pixel_dimensions, Some((IMAGE, IMAGE)));
        assert_eq!(imported.num_labels, LABELS);
        assert_eq!(imported.graph.opset_import(""), Some(29));
        assert_eq!(imported.graph.opset_imports().len(), 1);
        assert!(
            imported
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        for (name, tensor) in &w {
            let name = source_name(name);
            let bound = imported.weights.named_initializer(&name);
            if name.starts_with("vision_model.head.") {
                assert!(bound.is_none(), "unobserved pooler tensor {name}");
                continue;
            }
            let bound = bound.unwrap_or_else(|| panic!("missing {name}"));
            let weight = bound.weight();
            assert_eq!(weight.dtype(), DataType::Float32, "{name}");
            assert_eq!(weight.dims(), tensor.shape, "{name}");
            let offsets = &header[name.as_str()]["data_offsets"];
            let begin = start + offsets[0].as_u64().unwrap() as usize;
            let end = start + offsets[1].as_u64().unwrap() as usize;
            let (_, offset, len) = imported.weights.external_mmap_provenance(weight).unwrap();
            assert_eq!((offset, len), (begin, end - begin), "{name}");
            assert_eq!(
                imported.weights.bytes(weight).unwrap(),
                &file[begin..end],
                "{name}"
            );
        }
        let mut runtime = InferenceSession::builder()
            .model_graph(imported.graph, imported.weights)
            .device(DevicePreference::Cpu)
            .option("optimization", if head { "none" } else { "all" })
            .build()
            .unwrap();
        assert_eq!(runtime.outputs()[0].name, "logits");
        let output = runtime.run(&[("pixel_values", &input)]).unwrap();
        let [logits] = output.as_slice() else {
            panic!("expected raw logits only");
        };
        assert_eq!(logits.shape, [1, LABELS]);
        for (row, (actual, expected)) in logits
            .to_vec_f32()
            .into_iter()
            .zip(reference(&w, &pixels))
            .enumerate()
        {
            assert!(
                (actual - expected).abs() < 5e-4,
                "vision_use_head={head}, logit {row}: Native={actual}, scalar={expected}"
            );
        }
    }
}

#[test]
fn siglip_classifier_rejects_nonmatching_routes_config_and_checkpoint_layout() {
    let invalid_config = |config: Value, expected: &str| {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("config.json"), config.to_string()).unwrap();
        let error = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("reject unsupported config before opening weights");
        assert!(format!("{error:#}").contains(expected), "{error:#}");
    };
    let mut paired = config(false);
    paired["architectures"] = json!(["SiglipModel"]);
    invalid_config(paired, "paired SiglipModel");
    let mut half = config(false);
    half["dtype"] = json!("bfloat16");
    invalid_config(half, "requires original Float32 weights");
    let mut interpolated = config(false);
    interpolated["vision_config"]["interpolate_pos_encoding"] = json!(true);
    invalid_config(interpolated, "interpolate_pos_encoding");

    let mut w_pos = fixture(false);
    w_pos.get_mut(POSITION_KEY).unwrap().shape.insert(0, 1);
    let mut w_head = fixture(true);
    w_head.remove(PROBE_KEY).unwrap();
    for (w, c, missing) in [
        (w_pos, config(false), POSITION_KEY),
        (w_head, config(true), PROBE_KEY),
    ] {
        let root = tempfile::tempdir().unwrap();
        write_mapped_checkpoint(root.path(), &w, &c, |n| Some(source_name(n)), &[]);
        let error = import_image_classification_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("reject inconsistent original weight roles");
        assert!(format!("{error:#}").contains(missing), "{error:#}");
        let features = import_image_feature_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("do not advertise a SigLIP vision feature route");
        assert!(format!("{features:#}").contains("raw classification logits only"));
    }
}
