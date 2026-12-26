use super::{Admission, SourceTensor, Weights, gelu_exact, linear, norm};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_qianfan_ocr_projected_vision_checkpoint,
    import_qianfan_ocr_projector_checkpoint, import_qianfan_ocr_stem_checkpoint,
    import_qianfan_ocr_vision_checkpoint,
};
use serde_json::json;
use std::{fs, sync::Arc};

const MEMBER: &str = "model-00002-of-00002.safetensors";
const EXTRA: &str = "language_model.model.layers.23.self_attn.q_proj.weight";
const PATCH_W: &str = "vision_model.embeddings.patch_embedding.weight";
const PATCH_B: &str = "vision_model.embeddings.patch_embedding.bias";
const CLS: &str = "vision_model.embeddings.class_embedding";
const POS: &str = "vision_model.embeddings.position_embedding";
const BLOCK: &str = "vision_model.encoder.layers.0";

fn narrow(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn encode(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
        .collect()
}

#[test]
fn qianfan_bfloat16_projector_preserves_patch_order_and_ignores_unrelated_duplicates() {
    let root = tempfile::tempdir().unwrap();
    let mut config = json!({
        "model_type": "qianfan_ocr",
        "architectures": ["QianfanOCRForConditionalGeneration"],
        "vision_config": {"model_type": "qianfan_ocr_vision", "hidden_size": 2, "image_size": 8,
            "patch_size": 2, "num_attention_heads": 1, "num_hidden_layers": 1, "intermediate_size": 3},
        "text_config": {"hidden_size": 3}, "downsample_ratio": 0.5,
        "ps_version": "v2", "torch_dtype": "bfloat16",
    });
    let mut weights: Weights = [
        ("mlp1.0.weight", vec![8]),
        ("mlp1.0.bias", vec![8]),
        ("mlp1.1.weight", vec![3, 8]),
        ("mlp1.1.bias", vec![3]),
        ("mlp1.3.weight", vec![3, 3]),
        ("mlp1.3.bias", vec![3]),
        (EXTRA, vec![1]),
        (PATCH_W, vec![2, 3, 2, 2]),
        (PATCH_B, vec![2]),
        (CLS, vec![1, 1, 2]),
        (POS, vec![1, 17, 2]),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (name, shape))| {
        let values = (0..shape.iter().product())
            .map(|j| {
                narrow(
                    ((i * 7 + j * 11 + j / 7) as f32 * 0.42).sin() * 0.3
                        + if i == 0 { 1. } else { 0. },
                )
            })
            .collect();
        (name.to_owned(), SourceTensor { shape, values })
    })
    .collect();
    for (i, (role, shape)) in [
        ("norm1.weight", vec![2]),
        ("norm1.bias", vec![2]),
        ("attn.qkv.weight", vec![6, 2]),
        ("attn.qkv.bias", vec![6]),
        ("attn.proj.weight", vec![2, 2]),
        ("attn.proj.bias", vec![2]),
        ("ls1", vec![2]),
        ("norm2.weight", vec![2]),
        ("norm2.bias", vec![2]),
        ("mlp.fc1.weight", vec![3, 2]),
        ("mlp.fc1.bias", vec![3]),
        ("mlp.fc2.weight", vec![2, 3]),
        ("mlp.fc2.bias", vec![2]),
        ("ls2", vec![2]),
    ]
    .into_iter()
    .enumerate()
    {
        let values = (0..shape.iter().product())
            .map(|j| {
                narrow(
                    ((i * 19 + j * 7) % 29) as f32 / 32. - 0.375
                        + if role == "norm1.weight" || role == "norm2.weight" {
                            1.
                        } else {
                            0.
                        },
                )
            })
            .collect();
        weights.insert(format!("{BLOCK}.{role}"), SourceTensor { shape, values });
    }
    let mut index = serde_json::Map::new();
    let mut header = serde_json::Map::new();
    let mut body = Vec::new();
    for (key, tensor) in &weights {
        let start = body.len();
        body.extend(encode(&tensor.values));
        header.insert(
            key.clone(),
            json!({"dtype":"BF16","shape":tensor.shape,"data_offsets":[start,body.len()]}),
        );
        index.insert(
            key.clone(),
            json!(if key == EXTRA {
                "model-00001-of-00002.safetensors"
            } else {
                MEMBER
            }),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    fs::write(
        root.path().join(MEMBER),
        [(header.len() as u64).to_le_bytes().to_vec(), header, body].concat(),
    )
    .unwrap();
    fs::write(
        root.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map":index})).unwrap(),
    )
    .unwrap();
    let cfg_path = root.path().join("config.json");
    fs::write(&cfg_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let import = || {
        import_qianfan_ocr_projector_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let output = import().unwrap();
    assert_eq!(output.input_grid, 4);
    assert_eq!(output.dtype, DataType::BFloat16);
    assert_eq!(output.graph.opset_import(""), Some(29));
    assert!(
        output
            .graph
            .nodes()
            .iter()
            .all(|(_, n)| n.is_default_domain())
    );
    assert!(output.weights.named_initializer(EXTRA).is_none());
    for (key, tensor) in weights.iter().filter(|(key, _)| key.starts_with("mlp1.")) {
        let bound = output.weights.named_initializer(key).unwrap();
        let (_, _, len) = output
            .weights
            .external_mmap_provenance(bound.weight())
            .unwrap();
        assert_eq!(len, tensor.values.len() * 2);
        assert_eq!(bound.weight().dtype(), DataType::BFloat16);
        assert_eq!(
            output.weights.bytes(bound.weight()).unwrap(),
            encode(&tensor.values)
        );
    }

    let x: Vec<_> = (0..64)
        .map(|i| narrow(((i * 13 + i / 7) as f32 * 0.31).cos()))
        .collect();
    let mut expected = Vec::new();
    for tile in x.chunks_exact(32) {
        for [a, b, c, d] in [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]] {
            let row: Vec<_> = [a, b, c, d]
                .into_iter()
                .flat_map(|i| [tile[2 * i], tile[2 * i + 1]])
                .collect();
            let normalized: Vec<_> = norm(&weights, "mlp1.0", &row, 1e-5)
                .into_iter()
                .map(narrow)
                .collect();
            let up: Vec<_> = linear(&weights, "mlp1.1", &normalized)
                .into_iter()
                .map(|x| narrow(gelu_exact(narrow(x))))
                .collect();
            expected.extend(linear(&weights, "mlp1.3", &up).into_iter().map(narrow));
        }
    }
    let mut projector = InferenceSession::builder()
        .model_graph(output.graph, output.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let input = Tensor::from_raw(DataType::BFloat16, vec![2, 16, 2], &encode(&x)).unwrap();
    let result = projector.run(&[("image_features", &input)]).unwrap();
    assert_eq!(result[0].shape, [2, 4, 3]);
    assert_eq!(result[0].dtype, DataType::BFloat16);
    for (i, (bytes, want)) in result[0]
        .as_bytes()
        .chunks_exact(2)
        .zip(expected)
        .enumerate()
    {
        let got = bf16::from_le_bytes(bytes.try_into().unwrap()).to_f32();
        assert!(
            (got - want).abs() < 0.003,
            "row element {i}: {got} vs {want}"
        );
    }

    let import_stem = || {
        import_qianfan_ocr_stem_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let stem = import_stem().unwrap();
    assert_eq!(stem.image_size.get(), 8);
    assert_eq!(stem.dtype, DataType::BFloat16);
    assert_eq!(stem.graph.opset_import(""), Some(29));
    for key in [PATCH_W, PATCH_B, CLS, POS] {
        let bound = stem.weights.named_initializer(key).unwrap();
        assert!(
            stem.weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
        assert_eq!(
            stem.weights.bytes(bound.weight()).unwrap(),
            encode(&weights[key].values)
        );
    }
    for key in [EXTRA, "mlp1.0.weight"] {
        assert!(stem.weights.named_initializer(key).is_none());
    }
    let pixels: Vec<_> = (0..384)
        .map(|i| ((i * 7 + i / 13) % 67) as f32 / 31. - 1.)
        .collect();
    let mut expected = Vec::new();
    for tile in pixels.chunks_exact(192) {
        let pos = &weights[POS].values;
        expected.extend(
            weights[CLS]
                .values
                .iter()
                .zip(pos)
                .map(|(a, b)| narrow(a + b)),
        );
        for y in (0..8).step_by(2) {
            for x in (0..8).step_by(2) {
                let mut patch = Vec::new();
                for channel in 0..3 {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            patch.push(narrow(tile[channel * 64 + (y + dy) * 8 + x + dx]));
                        }
                    }
                }
                let row = 1 + y / 2 * 4 + x / 2;
                for (i, kernel) in weights[PATCH_W].values.chunks_exact(12).enumerate() {
                    let dot: f32 = patch.iter().zip(kernel).map(|(a, b)| a * b).sum();
                    expected.push(narrow(
                        narrow(dot + weights[PATCH_B].values[i]) + pos[row * 2 + i],
                    ));
                }
            }
        }
    }
    let mut session = InferenceSession::builder()
        .model_graph(stem.graph, stem.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let pixels = Tensor::from_f32(&[2, 3, 8, 8], &pixels).unwrap();
    let result = session.run(&[("pixel_values", &pixels)]).unwrap();
    assert_eq!(result[0].shape, [2, 17, 2]);
    assert_eq!(result[0].dtype, DataType::BFloat16);
    assert_eq!(result[0].as_bytes(), encode(&expected));
    let vision = import_qianfan_ocr_vision_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    let qkv_key = format!("{BLOCK}.attn.qkv.weight");
    let qkv = vision.weights.named_initializer(&qkv_key).unwrap();
    assert!(
        vision
            .weights
            .external_mmap_provenance(qkv.weight())
            .is_some()
    );
    assert_eq!(
        vision.weights.bytes(qkv.weight()).unwrap(),
        encode(&weights[&qkv_key].values)
    );
    let affine = |role: &str, x: &[f32]| {
        linear(&weights, &format!("{BLOCK}.{role}"), x)
            .into_iter()
            .map(narrow)
            .collect::<Vec<_>>()
    };
    let normed = |role: &str, x: &[f32]| {
        norm(&weights, &format!("{BLOCK}.{role}"), x, 1e-6)
            .into_iter()
            .map(narrow)
            .collect::<Vec<_>>()
    };
    let mut trunk_expected = Vec::new();
    for tile in expected.chunks_exact(34) {
        let packed: Vec<_> = tile
            .chunks_exact(2)
            .map(|row| affine("attn.qkv", &normed("norm1", row)))
            .collect();
        for (row, q) in tile.chunks_exact(2).zip(&packed) {
            let scores: Vec<_> = packed
                .iter()
                .map(|k| {
                    narrow(narrow(q[0] * k[2] + q[1] * k[3]) * std::f32::consts::FRAC_1_SQRT_2)
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<_> = scores.iter().map(|&s| (s - max).exp()).collect();
            let sum: f32 = exp.iter().sum();
            let ctx: [f32; 2] = std::array::from_fn(|i| {
                narrow(
                    exp.iter()
                        .zip(&packed)
                        .map(|(p, v)| narrow(p / sum) * v[4 + i])
                        .sum(),
                )
            });
            let z = affine("attn.proj", &ctx);
            let row: Vec<_> = (0..2)
                .map(|i| narrow(row[i] + narrow(z[i] * weights[&format!("{BLOCK}.ls1")].values[i])))
                .collect();
            let z = affine("mlp.fc1", &normed("norm2", &row));
            let z: Vec<_> = z.into_iter().map(|x| narrow(gelu_exact(x))).collect();
            let z = affine("mlp.fc2", &z);
            trunk_expected.extend((0..2).map(|i| {
                narrow(row[i] + narrow(z[i] * weights[&format!("{BLOCK}.ls2")].values[i]))
            }));
        }
    }
    let mut session = InferenceSession::builder()
        .model_graph(vision.graph, vision.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let result = session.run(&[("pixel_values", &pixels)]).unwrap();
    assert_eq!(result[0].shape, [2, 17, 2]);
    assert_eq!(result[0].as_bytes(), encode(&trunk_expected));
    assert_eq!(result[1].shape, [2, 16, 2]);
    assert_eq!(
        result[1].as_bytes(),
        encode(
            &trunk_expected
                .chunks_exact(34)
                .flat_map(|tile| tile[2..].iter().copied())
                .collect::<Vec<_>>()
        )
    );
    let expected = projector.run(&[("image_features", &result[1])]).unwrap();
    let combined = import_qianfan_ocr_projected_vision_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    for key in [PATCH_W, qkv_key.as_str(), "mlp1.3.weight"] {
        let bound = combined.weights.named_initializer(key).unwrap();
        assert!(
            combined
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
    }
    assert!(combined.weights.named_initializer(EXTRA).is_none());
    let mut combined = InferenceSession::builder()
        .model_graph(combined.graph, combined.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let projected = combined.run(&[("pixel_values", &pixels)]).unwrap();
    assert_eq!(projected.len(), 1);
    assert_eq!(projected[0].shape, [2, 4, 3]);
    assert_eq!(projected[0].as_bytes(), expected[0].as_bytes());
    config["ps_version"] = json!("v1");
    fs::write(&cfg_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let err = import().err().expect("v1 uses a different raster order");
    assert!(format!("{err:#}").contains("v2 patch shuffle"));
    config["vision_config"]["use_absolute_position_embeddings"] = json!(false);
    fs::write(cfg_path, serde_json::to_vec(&config).unwrap()).unwrap();
    assert!(format!("{:#}", import_stem().err().unwrap()).contains("learned positions"));
}
