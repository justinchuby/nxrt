use super::{
    Admission, HIDDEN, SourceTensor, Weights, clip_text, linear, siglip_classifier, siglip_text,
    tanh_gelu, write_mapped_checkpoint,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, SiglipVisionInput, import_siglip_checkpoint};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc};

const IMAGE: usize = 5;
const SCALE: f32 = 1.17;
const BIAS: f32 = -0.83;

pub(super) fn write(
    root: &Path,
    text: &Weights,
    vision: &Weights,
    config: &Value,
    terms: &[(&str, &[usize], &[f32])],
) {
    let tensors: Weights = text
        .iter()
        .map(|(key, tensor)| (format!("text_model.{key}"), tensor))
        .chain(
            vision
                .iter()
                .filter(|(key, _)| !key.starts_with("classifier."))
                .map(|(key, tensor)| (siglip_classifier::source_name(key), tensor)),
        )
        .map(|(key, tensor)| {
            (
                key,
                SourceTensor {
                    shape: tensor.shape.clone(),
                    values: tensor.values.clone(),
                },
            )
        })
        .collect();
    write_mapped_checkpoint(root, &tensors, config, |key| Some(key.into()), terms);
}

fn config(head: bool, width: usize) -> Value {
    let mut text = siglip_text::config(false);
    text["architectures"] = Value::Null;
    text["projection_size"] = json!(width);
    json!({
        "model_type":"siglip", "architectures":["SiglipModel"], "text_config":text,
        "vision_config":siglip_classifier::config(head)["vision_config"], "dtype":"float32"
    })
}

fn unit(mut row: Vec<f32>) -> Vec<f32> {
    let scale = row.iter().map(|x| x * x).sum::<f32>().sqrt();
    row.iter_mut().for_each(|x| *x /= scale);
    row
}

#[test]
fn siglip_joint_preserves_learned_scale_and_bias_for_asymmetric_batches() {
    let root = tempfile::tempdir().unwrap();
    let text = siglip_text::fixture(HIDDEN);
    let vision = siglip_classifier::fixture(true);
    write(
        root.path(),
        &text,
        &vision,
        &config(true, HIDDEN),
        &[
            ("logit_scale", &[1], &[SCALE]),
            ("logit_bias", &[1], &[BIAS]),
        ],
    );
    let model =
        import_siglip_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(
        (
            model.vision_input,
            model.projected_width,
            model.max_sequence_length
        ),
        (
            SiglipVisionInput::FixedGrid { image_size: IMAGE },
            HIDDEN,
            7
        )
    );
    assert_eq!(model.graph.opset_import(""), Some(29));
    assert!(model.graph.nodes().values().all(|n| n.is_default_domain()));
    assert!(!model.graph.nodes().values().any(|n| n.op_type == "Sigmoid"));
    let file = fs::read(root.path().join("model.safetensors")).unwrap();
    let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&file[8..start]).unwrap();
    for key in [
        "logit_scale",
        "logit_bias",
        "vision_model.head.attention.in_proj_weight",
        "text_model.head.bias",
    ] {
        let bound = model.weights.named_initializer(key).unwrap();
        let (_, offset, len) = model
            .weights
            .external_mmap_provenance(bound.weight())
            .unwrap();
        let range = &header[key]["data_offsets"];
        let from = start + range[0].as_u64().unwrap() as usize;
        let to = start + range[1].as_u64().unwrap() as usize;
        assert_eq!((offset, len), (from, to - from));
        assert_eq!(
            model.weights.bytes(bound.weight()).unwrap(),
            &file[from..to]
        );
    }

    let ids = [[9, 3, 5, 0, 0], [1, 5, 9, 3, 8], [2, 4, 8, 1, 5]];
    let keep = [[1, 1, 1, 0, 0], [1, 0, 1, 1, 1], [1, 1, 1, 1, 0]];
    let pixels: Vec<_> = (0..2 * 3 * IMAGE * IMAGE)
        .map(|i| ((i * 11) % 31) as f32 * 0.08 - 0.9)
        .collect();
    let texts: Vec<_> = ids
        .iter()
        .zip(keep)
        .map(|(ids, keep)| {
            let rows = clip_text::reference_with_attention(&text, ids, &keep, false, tanh_gelu);
            unit(linear(&text, "head", rows.last().unwrap()))
        })
        .collect();
    let images: Vec<_> = pixels
        .chunks_exact(3 * IMAGE * IMAGE)
        .map(|pixels| {
            let rows = siglip_classifier::reference_tokens(&vision, pixels);
            unit(siglip_classifier::reference_probe(&vision, &rows))
        })
        .collect();
    let logit = |text: &[f32], image: &[f32]| {
        text.iter().zip(image).map(|(x, y)| x * y).sum::<f32>() * SCALE.exp() + BIAS
    };
    let mut per_text = Vec::new();
    let mut per_image = vec![0.; images.len() * texts.len()];
    for (t, text) in texts.iter().enumerate() {
        for (i, image) in images.iter().enumerate() {
            let score = logit(text, image);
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
    let mask = Tensor::from_i64(&[3, 5], keep.as_flattened()).unwrap();
    let pixels = Tensor::from_f32(&[2, 3, IMAGE, IMAGE], &pixels).unwrap();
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
                ("attention_mask", &mask),
                ("pixel_values", &pixels),
            ])
            .unwrap();
        for ((tensor, shape), reference) in outputs
            .iter()
            .zip([[2, 3], [3, 2], [3, HIDDEN], [2, HIDDEN]])
            .zip(&expected)
        {
            assert_eq!(tensor.shape, shape);
            let values = tensor.to_vec_f32();
            assert_eq!(values.len(), reference.len());
            for (i, (&a, &b)) in values.iter().zip(reference).enumerate() {
                assert!((a - b).abs() < 5e-4, "{opt} [{i}]: Native={a} scalar={b}");
            }
        }
    }
}

#[test]
fn siglip_joint_requires_matching_readouts_and_original_affine_terms() {
    let root = tempfile::tempdir().unwrap();
    let text = siglip_text::fixture(HIDDEN);
    let vision = siglip_classifier::fixture(true);
    for (head, terms, expected) in [
        (
            true,
            &[("logit_scale", &[1][..], &[SCALE][..])][..],
            "missing logit_bias",
        ),
        (
            true,
            &[
                ("logit_scale", &[][..], &[SCALE][..]),
                ("logit_bias", &[1][..], &[BIAS][..]),
            ][..],
            "shape [1]",
        ),
        (false, &[][..], "vision_use_head"),
    ] {
        write(root.path(), &text, &vision, &config(head, HIDDEN), terms);
        let Err(err) =
            import_siglip_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        else {
            panic!("joint scoring requires both original affine terms and an enabled pooler");
        };
        assert!(format!("{err:#}").contains(expected), "{err:#}");
    }
    let text = siglip_text::fixture(HIDDEN + 1);
    write(
        root.path(),
        &text,
        &vision,
        &config(true, HIDDEN + 1),
        &[
            ("logit_scale", &[1], &[SCALE]),
            ("logit_bias", &[1], &[BIAS]),
        ],
    );
    let Err(err) =
        import_siglip_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
    else {
        panic!("different text and image projection widths cannot be scored");
    };
    assert!(format!("{err:#}").contains("same output width"), "{err:#}");
}
