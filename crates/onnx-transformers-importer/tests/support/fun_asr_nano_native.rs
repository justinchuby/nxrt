use super::*;
use onnx_transformers_importer::import_fun_asr_nano_encoder_checkpoint;

#[test]
fn fun_asr_nano_adaptor_packs_projected_rows_in_batch_major_order() {
    use onnx_transformers_importer::import_fun_asr_nano_adaptor_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = adaptor_config();
    let tensors = adaptor_tensors();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (graph, weights) = import_fun_asr_nano_adaptor_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for t in tensors {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let x = Tensor::from_raw(
        DataType::BFloat16,
        vec![2, 3, 2],
        &voxtral_bf16_bytes(&[1., 2., 33., -31., -1., 0., 99., -91., 0., 1., 2., 0.]),
    )
    .unwrap();
    let mask = mask(&[1, 0, 1, 0, 1, 1], [2, 3]);
    let y = session(graph, weights, "none")
        .run(&[("audio_hidden_states", &x), ("input_features_mask", &mask)])
        .unwrap();
    assert_eq!(y[0].shape, [4, 2]);
    assert_eq!(y[0].dtype, DataType::BFloat16);
    assert_eq!(
        y[0].as_bytes(),
        voxtral_bf16_bytes(&[-2.625, 2.625, 0.375, 1.125, -0.625, 1.625, 0.375, 3.625])
    );
}

fn mask(values: &[i64], shape: [usize; 2]) -> Tensor {
    let bytes = values
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect::<Vec<_>>();
    Tensor::from_raw(DataType::Int64, shape.to_vec(), &bytes).unwrap()
}

fn adaptor_config() -> Value {
    json!({
        "model_type": "fun_asr_nano", "dtype": "bfloat16",
        "audio_config": {"hidden_size": 2}, "text_config": {"hidden_size": 2},
        "adaptor_config": {"hidden_size": 2, "intermediate_size": 3, "num_hidden_layers": 1,
            "num_attention_heads": 1, "projector_hidden_size": 2}
    })
}

fn adaptor_tensors() -> Vec<SourceTensor> {
    let mut tensors: Vec<_> = [
        ("linear_1.weight", vec![2, 2], vec![1., 0., 0., 1.]),
        ("linear_1.bias", vec![2], vec![0.5, -0.5]),
        ("linear_2.weight", vec![2, 2], vec![0., -2., 1., 0.]),
        ("linear_2.bias", vec![2], vec![0.25, 1.]),
        ("layers.0.input_layernorm.weight", vec![2], vec![1.; 2]),
        ("layers.0.input_layernorm.bias", vec![2], vec![0.; 2]),
        (
            "layers.0.post_attention_layernorm.weight",
            vec![2],
            vec![1.; 2],
        ),
        (
            "layers.0.post_attention_layernorm.bias",
            vec![2],
            vec![0.; 2],
        ),
        ("layers.0.mlp.fc1.weight", vec![3, 2], vec![0.; 6]),
        ("layers.0.mlp.fc1.bias", vec![3], vec![0.; 3]),
        ("layers.0.mlp.fc2.weight", vec![2, 3], vec![0.; 6]),
        ("layers.0.mlp.fc2.bias", vec![2], vec![0.125; 2]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("model.multi_modal_projector.{key}"),
        shape,
        dtype: "BF16",
        bytes: voxtral_bf16_bytes(&data),
    })
    .collect();
    for p in ["q", "k", "v", "o"] {
        for (suffix, shape, n) in [("weight", vec![2, 2], 4), ("bias", vec![2], 2)] {
            tensors.push(SourceTensor {
                name: format!("model.multi_modal_projector.layers.0.self_attn.{p}_proj.{suffix}"),
                shape,
                dtype: "BF16",
                bytes: vec![0; 2 * n],
            });
        }
    }
    tensors
}

#[test]
fn fun_asr_nano_encoder_filters_values_with_asymmetric_padding() {
    use onnx_transformers_importer::{
        import_fun_asr_nano_adaptor_checkpoint, import_fun_asr_nano_audio_checkpoint,
    };
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type": "fun_asr_nano", "dtype": "bfloat16",
        "audio_config": {"model_type": "fun_asr_nano_encoder", "num_mel_bins": 2,
            "num_stacked_frames": 2, "hidden_size": 2, "intermediate_size": 3, "num_hidden_layers": 1,
            "num_timestamp_prediction_layers": 0, "num_attention_heads": 1,
            "fsmn_kernel_size": 2, "max_position_embeddings": 9}
    });
    let adaptor = adaptor_config();
    cfg["adaptor_config"] = adaptor["adaptor_config"].clone();
    cfg["text_config"] = adaptor["text_config"].clone();
    let mut tensors: Vec<_> = [
        ("input_layernorm.weight", vec![4], vec![1.; 4]),
        ("input_layernorm.bias", vec![4], vec![0.; 4]),
        ("self_attn.q_proj.weight", vec![2, 4], vec![0.; 8]),
        ("self_attn.q_proj.bias", vec![2], vec![0.; 2]),
        ("self_attn.k_proj.weight", vec![2, 4], vec![0.; 8]),
        ("self_attn.k_proj.bias", vec![2], vec![0.; 2]),
        ("self_attn.v_proj.weight", vec![2, 4], vec![0.; 8]),
        ("self_attn.v_proj.bias", vec![2], vec![1., 2.]),
        ("self_attn.o_proj.weight", vec![2, 2], vec![1., 0., 0., 1.]),
        ("self_attn.o_proj.bias", vec![2], vec![0.; 2]),
        (
            "self_attn.fsmn.conv.weight",
            vec![2, 1, 2],
            vec![1., 4., 0., 0.],
        ),
        ("post_attention_layernorm.weight", vec![2], vec![1.; 2]),
        ("post_attention_layernorm.bias", vec![2], vec![0.; 2]),
        ("mlp.fc1.weight", vec![3, 2], vec![0.; 6]),
        ("mlp.fc1.bias", vec![3], vec![0.; 3]),
        ("mlp.fc2.weight", vec![2, 3], vec![0.; 6]),
        ("mlp.fc2.bias", vec![2], vec![0.; 2]),
        ("final_layernorm.weight", vec![2], vec![1., 2.]),
        ("final_layernorm.bias", vec![2], vec![0.25, 0.5]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("model.audio_tower.layers.0.{key}"),
        shape,
        dtype: "BF16",
        bytes: voxtral_bf16_bytes(&data),
    })
    .collect();
    let encoder_roles = tensors.len();
    tensors.extend(adaptor_tensors());
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let imported = import_fun_asr_nano_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(imported.feature_width.get(), 4);
    assert_eq!(imported.max_frames.get(), 8);
    for t in &tensors[..encoder_roles] {
        let w = imported.weights.named_initializer(&t.name).unwrap();
        assert_eq!(imported.weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(imported.graph, imported.weights, "none");
    let mut run = |mask: &[i64]| {
        let n = mask.len();
        let x = Tensor::zeros(DataType::Float32, vec![1, n, 4]).unwrap();
        let bytes = mask
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>();
        let mask = Tensor::from_raw(DataType::Int64, vec![1, n], &bytes).unwrap();
        native
            .run(&[("input_features", &x), ("input_features_mask", &mask)])
            .unwrap()
    };
    let padded = run(&[1, 1, 0]);
    let short = run(&[1, 1]);
    assert_eq!(padded[0].shape, [1, 3, 2]);
    assert_eq!(padded[0].dtype, DataType::BFloat16);
    assert_eq!(&padded[0].as_bytes()[..8], short[0].as_bytes());
    // Before final LayerNorm the valid rows are [7, 4] and [3, 4].
    assert_eq!(
        short[0].as_bytes(),
        voxtral_bf16_bytes(&[1.25, -1.5, -0.75, 2.5])
    );
    let admission = Arc::new(Admission::default());
    let opts = ImportOptions::default();
    let mask = mask(&[1, 1, 0], [1, 3]);
    let (graph, weights) =
        import_fun_asr_nano_adaptor_checkpoint(root.path(), admission.clone(), opts).unwrap();
    let separate = session(graph, weights, "none")
        .run(&[
            ("audio_hidden_states", &padded[0]),
            ("input_features_mask", &mask),
        ])
        .unwrap();
    let audio = import_fun_asr_nano_audio_checkpoint(root.path(), admission, opts)
        .unwrap_or_else(|e| panic!("{e:#}"));
    for t in &tensors {
        let w = audio.weights.named_initializer(&t.name).unwrap();
        assert_eq!(audio.weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mel = Tensor::zeros(DataType::Float32, vec![1, 3, 4]).unwrap();
    let composed = session(audio.graph, audio.weights, "none")
        .run(&[("input_features", &mel), ("input_features_mask", &mask)])
        .unwrap();
    assert_eq!(composed.len(), 2);
    for (actual, expected) in composed.iter().zip([&padded[0], &separate[0]]) {
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.dtype, expected.dtype);
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    let standalone = tempfile::tempdir().unwrap();
    let mut audio_cfg = cfg["audio_config"].clone();
    audio_cfg["architectures"] = json!(["FunAsrNanoEncoder"]);
    audio_cfg["dtype"] = json!("bfloat16");
    let bare_tensors = tensors[..encoder_roles]
        .iter()
        .map(|tensor| SourceTensor {
            name: tensor
                .name
                .strip_prefix("model.audio_tower.")
                .unwrap()
                .into(),
            shape: tensor.shape.clone(),
            dtype: tensor.dtype,
            bytes: tensor.bytes.clone(),
        })
        .collect::<Vec<_>>();
    write_checkpoint(standalone.path(), &audio_cfg, &bare_tensors, true);
    let admission = Arc::new(Admission::default());
    let bare = import_fun_asr_nano_encoder_checkpoint(standalone.path(), admission.clone(), opts)
        .unwrap_or_else(|e| panic!("{e:#}"));
    for tensor in &bare_tensors {
        let weight = bare.weights.named_initializer(&tensor.name).unwrap();
        assert_eq!(bare.weights.bytes(weight.weight()).unwrap(), tensor.bytes);
    }
    let actual = session(bare.graph, bare.weights, "none")
        .run(&[("input_features", &mel), ("input_features_mask", &mask)])
        .unwrap();
    assert_eq!(actual.len(), padded.len());
    for (actual, expected) in actual.iter().zip(&padded) {
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.dtype, expected.dtype);
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    let Err(error) = import_fun_asr_nano_audio_checkpoint(standalone.path(), admission, opts)
    else {
        panic!("composed audio import accepted a standalone encoder");
    };
    assert!(
        error
            .to_string()
            .contains("supply the checkpoint with the adaptor")
    );
}
