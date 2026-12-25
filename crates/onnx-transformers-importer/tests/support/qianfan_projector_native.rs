use super::{Admission, SourceTensor, Weights, gelu_exact, linear, norm};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_qianfan_ocr_projector_checkpoint};
use serde_json::json;
use std::{fs, sync::Arc};

const MEMBER: &str = "model-00002-of-00002.safetensors";
const EXTRA: &str = "language_model.model.layers.23.self_attn.q_proj.weight";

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
        "vision_config": {"hidden_size": 2, "image_size": 8, "patch_size": 2},
        "text_config": {"hidden_size": 3}, "downsample_ratio": 0.5,
        "ps_version": "v2", "torch_dtype": "bfloat16",
    });
    let weights: Weights = [
        ("mlp1.0.weight", vec![8]),
        ("mlp1.0.bias", vec![8]),
        ("mlp1.1.weight", vec![3, 8]),
        ("mlp1.1.bias", vec![3]),
        ("mlp1.3.weight", vec![3, 3]),
        ("mlp1.3.bias", vec![3]),
        (EXTRA, vec![1]),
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
    for (key, tensor) in weights.iter().filter(|(key, _)| key.as_str() != EXTRA) {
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
    let mut session = InferenceSession::builder()
        .model_graph(output.graph, output.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let input = Tensor::from_raw(DataType::BFloat16, vec![2, 16, 2], &encode(&x)).unwrap();
    let result = session.run(&[("image_features", &input)]).unwrap();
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
    config["ps_version"] = json!("v1");
    fs::write(&cfg_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let err = import().err().expect("v1 uses a different raster order");
    assert!(format!("{err:#}").contains("v2 patch shuffle"));
}
