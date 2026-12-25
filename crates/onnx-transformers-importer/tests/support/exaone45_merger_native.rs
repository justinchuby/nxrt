use super::Admission;
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_exaone45_merger_checkpoint};
use serde_json::json;
use std::{fs, sync::Arc};

fn encode(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
        .collect()
}

#[test]
fn exaone45_merger_reads_original_parent_shard_and_matches_bf16_arithmetic() {
    let root = tempfile::tempdir().unwrap();
    let mut config = json!({
        "model_type": "exaone4_5", "architectures": ["Exaone4_5_ForConditionalGeneration"],
        "vision_config": {"model_type": "exaone4_5_vision", "dtype": "bfloat16",
            "hidden_size": 2, "out_hidden_size": 1, "spatial_merge_size": 2}
    });
    let cfg = root.path().join("config.json");
    fs::write(&cfg, serde_json::to_vec(&config).unwrap()).unwrap();
    let mut header = serde_json::Map::new();
    let mut index = serde_json::Map::new();
    let mut data = Vec::new();
    let w0: Vec<_> = (0..64)
        .map(|i| ((i * 3 + i / 8) % 13) as f32 / 16. - 0.375)
        .collect();
    let b0 = [0.125, -0.125, 0., 0.25, 0., -0.25, 0.5, -0.5];
    let w2 = [0.125, -0.25, 0.375, -0.5, 0.625, -0.75, 0.875, 1.];
    let weights: [(&str, &[usize], &[f32]); 6] = [
        ("model.visual.merger.ln_q.weight", &[2], &[0.75, 1.25]),
        ("model.visual.merger.mlp.0.weight", &[8, 8], &w0),
        ("model.visual.merger.mlp.0.bias", &[8], &b0),
        ("model.visual.merger.mlp.2.weight", &[1, 8], &w2),
        ("model.visual.merger.mlp.2.bias", &[1], &[0.125]),
        ("model.visual.patch_embed.proj.weight", &[1], &[1.]),
    ];
    for (name, shape, values) in weights {
        let start = data.len();
        data.extend(encode(values));
        header.insert(
            name.into(),
            json!({"dtype":"BF16","shape":shape,"data_offsets":[start,data.len()]}),
        );
        index.insert(name.into(), json!("visual.safetensors"));
    }
    index.insert(
        "model.language_model.weight".into(),
        json!("not-needed.safetensors"),
    );
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    fs::write(
        root.path().join("visual.safetensors"),
        [(header.len() as u64).to_le_bytes().to_vec(), header, data].concat(),
    )
    .unwrap();
    fs::write(
        root.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map":index})).unwrap(),
    )
    .unwrap();
    let import = || {
        import_exaone45_merger_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let m = import().unwrap();
    assert_eq!(m.graph.opset_import(""), Some(29));
    for (name, _, values) in &weights[..5] {
        let bound = m.weights.named_initializer(name).unwrap();
        assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
        assert_eq!(m.weights.bytes(bound.weight()).unwrap(), encode(values));
    }
    assert!(m.weights.named_initializer(weights[5].0).is_none());
    let rows = [
        1., 2., -2., 0.5, 0.25, -3., 1.5, 1., 3., 1., 2., -4., 0.5, -0.25, -2., -1.,
    ];
    // Scalar RMS, affine and exact-erf GELU reference with source BF16 rounding.
    let expected = [0.91015625, 0.46875];
    let mut session = InferenceSession::builder()
        .model_graph(m.graph, m.weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let input = Tensor::from_raw(DataType::BFloat16, vec![2, 4, 2], &encode(&rows)).unwrap();
    let result = session.run(&[("patch_hidden_states", &input)]).unwrap();
    assert_eq!(result[0].shape, [2, 1]);
    assert_eq!(result[0].dtype, DataType::BFloat16);
    assert_eq!(result[0].as_bytes(), encode(&expected));

    config["vision_config"]["spatial_merge_size"] = json!(3);
    fs::write(cfg, serde_json::to_vec(&config).unwrap()).unwrap();
    let err = import()
        .err()
        .expect("reject weights with mismatched grouped width");
    assert!(format!("{err:#}").contains("mlp.0.weight"));
}
