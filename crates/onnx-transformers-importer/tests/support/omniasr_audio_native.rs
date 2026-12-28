use super::*;
use onnx_transformers_importer::{import_omniasr_audio_checkpoint, import_omniasr_ctc_checkpoint};

#[test]
fn omniasr_preserves_original_weights_and_subsamples_padding_before_position_conv() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "omniasr_ctc", "dtype": "float32", "architectures": ["OmniASRForCTC"],
        "vocab_size": 3, "blank_token_id": 2,
        "audio_config": {"model_type": "omniasr_audio", "hidden_size": 2,
            "conv_dim": [2], "conv_kernel": [2], "conv_stride": [1], "conv_bias": true,
            "num_attention_heads": 1, "num_hidden_layers": 1, "num_conv_pos_embeddings": 2,
            "num_conv_pos_embedding_groups": 2, "intermediate_size": 2,
            "layer_norm_eps": 0.03125, "hidden_act": "gelu"}
    });
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        tensors.push(SourceTensor {
            name: format!("model.audio_tower.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
    };
    let identity = [1., 0., 0., 1.];
    add(
        "subsampling.conv_layers.0.conv.weight",
        &[2, 1, 2],
        &[1., 0., -1., 0.],
    );
    add("subsampling.conv_layers.0.conv.bias", &[2], &[0.; 2]);
    add("subsampling.projection.weight", &[2, 2], &identity);
    add("subsampling.projection.bias", &[2], &[0.; 2]);
    add(
        "encode_positions.conv.weight",
        &[2, 1, 2],
        &[0.5, 1., -0.5, 0.5],
    );
    add("encode_positions.conv.bias", &[2], &[0.; 2]);
    for norm in [
        "subsampling.conv_layers.0.layer_norm",
        "subsampling.layer_norm",
        "layer_norm",
        "layers.0.layer_norm",
        "layers.0.final_layer_norm",
    ] {
        add(&format!("{norm}.weight"), &[2], &[1.; 2]);
        add(&format!("{norm}.bias"), &[2], &[0.; 2]);
    }
    for layer in [
        "attention.q_proj",
        "attention.k_proj",
        "attention.v_proj",
        "attention.out_proj",
        "feed_forward.intermediate_dense",
        "feed_forward.output_dense",
    ] {
        let weight = if matches!(layer, "attention.v_proj" | "attention.out_proj") {
            identity
        } else {
            [0.; 4]
        };
        add(&format!("layers.0.{layer}.weight"), &[2, 2], &weight);
        add(&format!("layers.0.{layer}.bias"), &[2], &[0.; 2]);
    }
    let audio_roles = tensors.len();
    for (role, shape, data) in [
        ("weight", vec![3, 2], vec![1f32, 2., 0., 1., -1., 0.]),
        ("bias", vec![3], vec![0.125, 0.25, -0.5]),
    ] {
        tensors.push(SourceTensor {
            name: format!("ctc_head.{role}"),
            shape,
            dtype: "F32",
            bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
        });
    }
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let import = |masked| {
        import_omniasr_audio_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            masked,
        )
        .unwrap_or_else(|e| panic!("{e:#}"))
    };
    let model = import(true);
    assert_eq!(model.minimum_samples, 2);
    assert!(model.weights.named_initializer("ctc_head.bias").is_none());
    for t in &tensors[..audio_roles] {
        let w = model.weights.named_initializer(&t.name).unwrap();
        assert_eq!(model.weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut masked = session(model.graph, model.weights, "none");
    let x = Tensor::from_f32(&[1, 1, 6], &[1., -2., 3., 91., -37., 63.]).unwrap();
    let keep = Tensor::from_i64(&[1, 6], &[1, 1, 1, 0, 0, 0]).unwrap();
    let y = masked
        .run(&[("input_values", &x), ("padding_mask", &keep)])
        .unwrap();
    let ctc = import_omniasr_ctc_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        true,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(ctc.vocab_size.get(), 3);
    assert_eq!(ctc.blank_token_id, 2);
    assert_eq!(ctc.minimum_samples, 2);
    for t in &tensors[audio_roles..] {
        let w = ctc.weights.named_initializer(&t.name).unwrap();
        assert_eq!(ctc.weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let ctc = session(ctc.graph, ctc.weights, "none")
        .run(&[("input_values", &x), ("padding_mask", &keep)])
        .unwrap();
    assert_eq!(ctc[0].shape, [1, 5, 3]);
    assert_eq!(ctc[1].as_bytes(), y[1].as_bytes());
    let expected = y[0]
        .to_vec_f32()
        .chunks_exact(2)
        .flat_map(|r| [r[0] + 2. * r[1] + 0.125, r[1] + 0.25, -r[0] - 0.5])
        .collect::<Vec<_>>();
    near(&ctc[0].to_vec_f32(), &expected, "OmniASR CTC affine");
    assert_eq!(y[0].shape, [1, 5, 2]);
    assert_eq!(y[1].dtype, DataType::Int32);
    assert_eq!(
        y[1].as_bytes(),
        [1i32, 1, 0, 0, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    let standalone = tempfile::tempdir().unwrap();
    let mut audio_cfg = cfg["audio_config"].clone();
    audio_cfg["architectures"] = json!(["OmniASRAudioModel"]);
    audio_cfg["dtype"] = json!("float32");
    let bare_tensors = tensors[..audio_roles]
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
    let bare = import_omniasr_audio_checkpoint(
        standalone.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        true,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(bare.minimum_samples, 2);
    for tensor in &bare_tensors {
        let weight = bare.weights.named_initializer(&tensor.name).unwrap();
        assert_eq!(bare.weights.bytes(weight.weight()).unwrap(), tensor.bytes);
    }
    let bare_output = session(bare.graph, bare.weights, "none")
        .run(&[("input_values", &x), ("padding_mask", &keep)])
        .unwrap();
    for (actual, expected) in bare_output.iter().zip(&y) {
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    let Err(error) = import_omniasr_ctc_checkpoint(
        standalone.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        true,
    ) else {
        panic!("CTC import accepted the standalone audio tower");
    };
    assert!(
        error
            .to_string()
            .contains("supply the checkpoint with the CTC head")
    );
    let model = import(false);
    let mut unmasked = session(model.graph, model.weights, "none");
    let x = Tensor::from_f32(&[1, 1, 3], &[1., -2., 3.]).unwrap();
    let short = unmasked.run(&[("input_values", &x)]).unwrap();
    assert_eq!(short.len(), 1);
    assert_eq!(short[0].shape, [1, 2, 2]);
    near(
        &y[0].to_vec_f32()[..4],
        &short[0].to_vec_f32(),
        "OmniASR valid frames",
    );
    // Scalar reference: valid conv -> projection -> even grouped position -> pre-norm attention.
    near(
        &short[0].to_vec_f32(),
        &[0.992_208_4, -0.992_208_4, -0.992_208_5, 0.992_208_5],
        "OmniASR eager reference",
    );
}
