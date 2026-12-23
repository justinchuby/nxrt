use super::{
    Admission, EPSILON, HIDDEN, SourceTensor, Weights, clip_classifier, clip_text, norm,
    write_mapped_checkpoint,
};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_clip_checkpoint};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const IMAGE: usize = 4;
const PROJECTION: usize = 4;
const SCALE: f32 = 1.17;
const SCALE_KEY: &str = "logit_scale";

fn config() -> Value {
    let mut text = clip_text::config("CLIPTextModelWithProjection", 5);
    text["architectures"] = Value::Null;
    text["projection_dim"] = json!(2);
    let mut vision = clip_classifier::config()["vision_config"].clone();
    vision["projection_dim"] = json!(3);
    json!({
        "model_type":"clip", "architectures":["CLIPModel"], "text_config":text,
        "vision_config":vision, "projection_dim":PROJECTION, "dtype":"float32",
        "logit_scale_init_value":0.25
    })
}

fn fixture() -> (Weights, Weights) {
    let text = clip_text::fixture(true);
    let mut vision = clip_classifier::fixture();
    vision.remove("classifier.weight").unwrap();
    vision.remove("classifier.bias").unwrap();
    vision.insert(
        "visual_projection.weight".into(),
        SourceTensor {
            shape: vec![PROJECTION, HIDDEN],
            values: (0..PROJECTION * HIDDEN)
                .map(|i| ((i * 13 + 19) % 31) as f32 * 0.051 - 0.71)
                .collect(),
        },
    );
    (text, vision)
}

fn write(root: &Path, text: &Weights, vision: &Weights, extras: &[(&str, &[usize], &[f32])]) {
    let mut w = Weights::new();
    for (name, tensor) in text {
        let name = if name == "text_projection.weight" {
            name.clone()
        } else {
            format!("text_model.{name}")
        };
        w.insert(
            name,
            SourceTensor {
                shape: tensor.shape.clone(),
                values: tensor.values.clone(),
            },
        );
    }
    for (name, tensor) in vision {
        let name = if name == "visual_projection.weight" {
            name.clone()
        } else {
            clip_classifier::source_name(name).unwrap()
        };
        w.insert(
            name,
            SourceTensor {
                shape: tensor.shape.clone(),
                values: tensor.values.clone(),
            },
        );
    }
    write_mapped_checkpoint(root, &w, &config(), |name| Some(name.into()), extras);
}

fn unit_projection(x: &[f32], weights: &SourceTensor) -> Vec<f32> {
    let mut values: Vec<f32> = weights
        .values
        .chunks_exact(x.len())
        .map(|w| w.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect();
    let norm = values.iter().map(|x| x * x).sum::<f32>().sqrt();
    values.iter_mut().for_each(|x| *x /= norm);
    values
}

#[test]
fn clip_joint_normalizes_both_towers_and_scales_asymmetric_scores() {
    let root = tempfile::tempdir().unwrap();
    let (text, vision) = fixture();
    write(root.path(), &text, &vision, &[(SCALE_KEY, &[], &[SCALE])]);
    let imported =
        import_clip_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(imported.image_size, IMAGE);
    assert_eq!(imported.projected_width, PROJECTION);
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
    for name in [
        SCALE_KEY,
        "text_projection.weight",
        "visual_projection.weight",
    ] {
        let bound = imported.weights.named_initializer(name).unwrap();
        assert_eq!(bound.weight().dtype(), DataType::Float32);
        let (_, offset, len) = imported
            .weights
            .external_mmap_provenance(bound.weight())
            .unwrap();
        let bytes = header[name]["data_offsets"].as_array().unwrap();
        let from = start + bytes[0].as_u64().unwrap() as usize;
        let to = start + bytes[1].as_u64().unwrap() as usize;
        assert_eq!((offset, len), (from, to - from));
        assert_eq!(
            imported.weights.bytes(bound.weight()).unwrap(),
            &file[from..to]
        );
    }
    let ids = [[1, 5, 11, 5, 11], [3, 10, 4, 1, 10], [3, 10, 4, 5, 10]];
    let mask = [[0, 1, 1, 1, 0], [1, 1, 0, 1, 1], [1, 1, 1, 1, 0]];
    let image_pixels: Vec<_> = (0..2 * 3 * IMAGE * IMAGE)
        .map(|i| ((i * 13 + 19) % 31) as f32 * 0.079 - 0.9)
        .collect();
    let text_rows: Vec<_> = ids
        .iter()
        .zip(mask)
        .map(|(ids, keep)| {
            let rows = clip_text::reference(&text, ids, &keep);
            let eos = ids.iter().position(|&id| id == 5).unwrap_or(0);
            unit_projection(&rows[eos], &text["text_projection.weight"])
        })
        .collect();
    let image_rows: Vec<_> = image_pixels
        .chunks_exact(3 * IMAGE * IMAGE)
        .map(|pixels| {
            let rows = clip_classifier::reference_tokens(&vision, pixels);
            unit_projection(
                &norm(&vision, "post_norm", &rows[0], EPSILON),
                &vision["visual_projection.weight"],
            )
        })
        .collect();
    let score = |text: &[f32], image: &[f32]| {
        text.iter().zip(image).map(|(x, y)| x * y).sum::<f32>() * SCALE.exp()
    };
    let per_text: Vec<_> = text_rows
        .iter()
        .flat_map(|t| image_rows.iter().map(|i| score(t, i)).collect::<Vec<_>>())
        .collect();
    let per_image: Vec<_> = image_rows
        .iter()
        .flat_map(|i| text_rows.iter().map(|t| score(t, i)).collect::<Vec<_>>())
        .collect();
    let text_expected: Vec<_> = text_rows.into_iter().flatten().collect();
    let image_expected: Vec<_> = image_rows.into_iter().flatten().collect();
    let ids = Tensor::from_i64(&[3, 5], ids.as_flattened()).unwrap();
    let mask = Tensor::from_i64(&[3, 5], mask.as_flattened()).unwrap();
    let pixels = Tensor::from_f32(&[2, 3, IMAGE, IMAGE], &image_pixels).unwrap();
    for opt in ["none", "all"] {
        let mut session = InferenceSession::builder()
            .model_graph(imported.graph.clone(), imported.weights.clone())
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
        let actual = session
            .run(&[
                ("input_ids", &ids),
                ("attention_mask", &mask),
                ("pixel_values", &pixels),
            ])
            .unwrap();
        for ((tensor, shape), expected) in actual
            .iter()
            .zip([[2, 3], [3, 2], [3, PROJECTION], [2, PROJECTION]])
            .zip([&per_image, &per_text, &text_expected, &image_expected])
        {
            assert_eq!(tensor.shape, shape);
            let values = tensor.to_vec_f32();
            assert_eq!(values.len(), expected.len());
            for (n, (&a, &b)) in values.iter().zip(expected).enumerate() {
                assert!((a - b).abs() < 7e-5, "{opt} [{n}] Native={a} scalar={b}");
            }
        }
    }
}

#[test]
fn clip_joint_requires_the_learned_logit_scale_scalar() {
    let root = tempfile::tempdir().unwrap();
    let (text, vision) = fixture();
    for (extras, diagnostic) in [
        (&[][..], "missing logit_scale"),
        (&[(SCALE_KEY, &[1][..], &[SCALE][..])][..], "Float32 scalar"),
    ] {
        write(root.path(), &text, &vision, extras);
        let Err(err) =
            import_clip_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        else {
            panic!("must not infer a temperature from config initialization metadata");
        };
        assert!(format!("{err:#}").contains(diagnostic), "{err:#}");
    }
}
