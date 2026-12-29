use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_embedding_gemma2_sentence_checkpoint, import_encoder_checkpoint,
};
use serde_json::json;
use std::{fs, sync::Arc};

#[test]
fn embedding_gemma2_audio_encoder_matches_staged_execution_across_layers() {
    use nxrt_ir::DataType;
    use onnx_transformers_importer::{
        EmbeddingGemma2AudioFeedForward as Stage,
        import_embedding_gemma2_audio_attention_checkpoint as attention,
        import_embedding_gemma2_audio_conv_checkpoint as convolution,
        import_embedding_gemma2_audio_encoder_checkpoint as encoder,
        import_embedding_gemma2_audio_feed_forward_checkpoint as ffn,
    };
    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let id = [1., 0., 0., 1.];
    for i in 0..2 {
        let mut add = |role: &str, shape: &[usize], values: &[f32]| {
            weights.insert(
                format!("layers.{i}.{role}"),
                SourceTensor {
                    shape: shape.to_vec(),
                    values: values.to_vec(),
                },
            );
        };
        for role in [
            "norm_pre_attn.weight",
            "norm_post_attn.weight",
            "lconv1d.pre_layer_norm.weight",
            "lconv1d.conv_norm.weight",
        ] {
            add(role, &[2], &[1., 1.]);
        }
        add("norm_out.weight", &[2], &[0.75 + i as f32 * 0.5, 1.25]);
        for role in [
            "self_attn.q_proj.linear.weight",
            "self_attn.k_proj.linear.weight",
            "self_attn.v_proj.linear.weight",
            "self_attn.post.linear.weight",
            "self_attn.relative_k_proj.weight",
        ] {
            add(role, &[2, 2], &id);
        }
        add("self_attn.per_dim_scale", &[2], &[0., -0.5]);
        add(
            "lconv1d.linear_start.linear.weight",
            &[4, 2],
            &[1., 0., 0., 1., 0.5, 0., 0., 0.5],
        );
        add("lconv1d.linear_end.linear.weight", &[2, 2], &id);
        add(
            "lconv1d.depthwise_conv1d.weight",
            &[2, 1, 2],
            &[0.5, 0.25, -0.25, 1.],
        );
        for stage in ["feed_forward1", "feed_forward2"] {
            let pre = format!("{stage}.pre_layer_norm.weight");
            let post = format!("{stage}.post_layer_norm.weight");
            let up = format!("{stage}.ffw_layer_1.linear.weight");
            let down = format!("{stage}.ffw_layer_2.linear.weight");
            add(&pre, &[2], &[1., 1.]);
            add(&post, &[2], &[1., 1.]);
            add(&up, &[8, 2], &[id, id, id, id].concat());
            let gain = if stage == "feed_forward1" {
                0.25
            } else {
                -0.25
            };
            add(
                &down,
                &[2, 8],
                &[
                    1., 0., gain, 0., 0., 0., 0., 0., 0., 1., 0., gain, 0., 0., 0., 0.,
                ],
            );
        }
    }
    let prefix = "audio_tower.";
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({
            "model_type": "embedding_gemma2", "dtype": "float32",
            "audio_config": {"model_type": "gemma4_audio", "hidden_size": 2, "num_hidden_layers": 2,
                "conv_kernel_size": 2, "num_attention_heads": 1, "attention_chunk_size": 2,
                "attention_context_left": 3, "attention_context_right": 0}
        }),
        |key| Some(format!("{prefix}{key}")),
        &[("audio_tower.output_proj.bias", &[1], &[1.])],
    );
    let options = ImportOptions::default();
    let admit = || Arc::new(Admission);
    let whole = encoder(root.path(), admit(), options).unwrap();
    assert_eq!(whole.graph.opset_import(""), Some(29));
    assert!(
        whole
            .weights
            .named_initializer("audio_tower.output_proj.bias")
            .is_none()
    );
    let bound = whole
        .weights
        .named_initializer("audio_tower.layers.1.norm_out.weight")
        .unwrap();
    assert!(
        whole
            .weights
            .external_mmap_provenance(bound.weight())
            .is_some()
    );
    let session = |graph, weights| {
        InferenceSession::builder()
            .model_graph(super::quality::checked(graph), weights)
            .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap()
    };
    let input = Tensor::from_f32(&[1, 5, 2], &[1., 2., 3., -2., 3., 1., -2., 4., 2., -1.]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 5], &[1, 1, 0, 1, 1]).unwrap();
    let actual = session(whole.graph, whole.weights)
        .run(&[
            ("audio_embeddings", &input),
            ("audio_attention_mask", &mask),
        ])
        .unwrap()
        .remove(0);
    let mut staged = input;
    for layer in 0..2 {
        let before = ffn(root.path(), admit(), options, layer, Stage::BeforeAttention).unwrap();
        staged = session(before.graph, before.weights)
            .run(&[("audio_hidden_states", &staged)])
            .unwrap()
            .remove(0);
        let attn = attention(root.path(), admit(), options, layer).unwrap();
        staged = session(attn.graph, attn.weights)
            .run(&[
                ("audio_hidden_states", &staged),
                ("audio_attention_mask", &mask),
            ])
            .unwrap()
            .remove(0);
        let conv = convolution(root.path(), admit(), options, layer).unwrap();
        staged = session(conv.graph, conv.weights)
            .run(&[("audio_hidden_states", &staged)])
            .unwrap()
            .remove(0);
        let after = ffn(
            root.path(),
            admit(),
            options,
            layer,
            Stage::AfterConvolution,
        )
        .unwrap();
        staged = session(after.graph, after.weights)
            .run(&[("audio_hidden_states", &staged)])
            .unwrap()
            .remove(0);
    }
    assert_eq!(actual.shape, [1, 5, 2]);
    for (got, want) in actual.to_vec_f32().iter().zip(staged.to_vec_f32()) {
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }
}

#[test]
fn embedding_gemma2_audio_attention_matches_block_relative_scores() {
    use nxrt_ir::DataType;
    use onnx_transformers_importer::import_embedding_gemma2_audio_attention_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let mut add = |key: String, shape, values| {
        weights.insert(key, SourceTensor { shape, values });
    };
    for norm in ["norm_pre_attn", "norm_post_attn"] {
        add(format!("{norm}.weight"), vec![2], vec![1.; 2]);
    }
    for role in ["q_proj", "k_proj", "v_proj", "post"] {
        add(
            format!("self_attn.{role}.linear.weight"),
            vec![2, 2],
            vec![1., 0., 0., 1.],
        );
    }
    add(
        "self_attn.relative_k_proj.weight".into(),
        vec![2, 2],
        vec![1., 0., 0., 1.],
    );
    add("self_attn.per_dim_scale".into(), vec![2], vec![0.; 2]);
    let prefix = "audio_tower.layers.0.";
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({
            "model_type": "embedding_gemma2", "dtype": "float32",
            "audio_config": {"model_type": "gemma4_audio", "hidden_size": 2, "num_hidden_layers": 1, "conv_kernel_size": 2,
                "num_attention_heads": 1, "attention_chunk_size": 2, "attention_context_left": 3, "attention_context_right": 0,
                "attention_logit_cap": 2., "attention_invalid_logits_value": -1e9}
        }),
        |key| Some(format!("{prefix}{key}")),
        &[],
    );
    let m = import_embedding_gemma2_audio_attention_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        0,
    )
    .unwrap();
    assert_eq!(m.graph.opset_import(""), Some(29));
    let initializer = m
        .weights
        .named_initializer(&format!("{prefix}self_attn.relative_k_proj.weight"))
        .unwrap();
    assert!(
        m.weights
            .external_mmap_provenance(initializer.weight())
            .is_some()
    );
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(m.graph), m.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let rows = [[1., 0.], [3., 4.], [1., 2.], [-1., 1.], [2., -1.]];
    let keep = [1, 0, 1, 1, 1];
    let input = Tensor::from_f32(&[1, 5, 2], &rows.concat()).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 5], &keep).unwrap();
    let out = session
        .run(&[
            ("audio_hidden_states", &input),
            ("audio_attention_mask", &mask),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [1, 5, 2]);
    let rms = |x: [f32; 2]| {
        let d = (0.5 * (x[0] * x[0] + x[1] * x[1]) + 1e-6).sqrt();
        x.map(|v| v / d)
    };
    let dot = |a: [f32; 2], b: [f32; 2]| a[0] * b[0] + a[1] * b[1];
    let values = rows.map(rms);
    for (i, got) in out[0].to_vec_f32().chunks_exact(2).enumerate() {
        let w = i % 2;
        let q = values[i].map(|x| x / 2f32.sqrt());
        let mut shifted = Vec::new();
        for _ in 0..2 {
            shifted.extend([2f32, 1., 0.].map(|v| dot(q, [v.sin(), v.cos()])));
            shifted.extend([0., 0.]);
        }
        let mut num = [0.; 2];
        let mut den = 0.;
        for j in 0..4 {
            let k = (i - w) as i64 + j as i64 - 2;
            if k < 0 || k > i as i64 || i as i64 - k >= 2 || keep[k as usize] == 0 {
                continue;
            }
            let v = values[k as usize];
            let k = v.map(|x| x * std::f32::consts::E.ln_1p() / 2f32.ln());
            let score = (2. * ((dot(q, k) + shifted[w * 4 + j]) / 2.).tanh()).exp();
            den += score;
            for a in 0..2 {
                num[a] += score * v[a];
            }
        }
        let expected = rms(num.map(|x| x / den));
        for a in 0..2 {
            assert!(
                (got[a] - rows[i][a] - expected[a]).abs() < 5e-5,
                "frame {i} channel {a}"
            );
        }
    }
    let path = root.path().join("config.json");
    let mut bad: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    bad["audio_config"]["attention_chunk_size"] = json!(8);
    fs::write(path, serde_json::to_vec(&bad).unwrap()).unwrap();
    let error = import_embedding_gemma2_audio_attention_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
        0,
    )
    .err()
    .expect("nonzero cross-query relative shifts are not implemented");
    assert!(format!("{error:#}").contains("nonzero score from the previous query"));
}

#[test]
fn embedding_gemma2_audio_feed_forward_preserves_residual_and_stage_final_norm() {
    use onnx_transformers_importer::{
        EmbeddingGemma2AudioFeedForward as Stage,
        import_embedding_gemma2_audio_feed_forward_checkpoint,
    };
    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let mut add = |key: String, shape, values| {
        weights.insert(key, SourceTensor { shape, values });
    };
    for (stage, gain) in [("feed_forward1", 1.), ("feed_forward2", -0.5)] {
        add(format!("{stage}.pre_layer_norm.weight"), vec![1], vec![1.]);
        add(
            format!("{stage}.post_layer_norm.weight"),
            vec![1],
            vec![0.75],
        );
        add(
            format!("{stage}.ffw_layer_1.linear.weight"),
            vec![4, 1],
            vec![gain, 0., 0., 0.],
        );
        add(
            format!("{stage}.ffw_layer_2.linear.weight"),
            vec![1, 4],
            vec![1., 0., 0., 0.],
        );
    }
    add("norm_out.weight".into(), vec![1], vec![2.]);
    let prefix = "audio_tower.layers.0.";
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({
            "model_type": "embedding_gemma2", "dtype": "float32",
            "audio_config": {"model_type": "gemma4_audio", "hidden_size": 1, "num_hidden_layers": 1,
                "conv_kernel_size": 2, "rms_norm_eps": 0.4, "gradient_clipping": 0.2,
                "residual_weight": 0.25, "use_clipped_linears": false}
        }),
        |key| Some(format!("{prefix}{key}")),
        &[],
    );
    for (stage, gain, final_norm) in [
        (Stage::BeforeAttention, 1., false),
        (Stage::AfterConvolution, -0.5, true),
    ] {
        let m = import_embedding_gemma2_audio_feed_forward_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            0,
            stage,
        )
        .unwrap();
        assert_eq!(m.graph.opset_import(""), Some(29));
        assert_eq!(
            m.weights
                .named_initializer(&format!("{prefix}norm_out.weight"))
                .is_some(),
            final_norm
        );
        let mut session = InferenceSession::builder()
            .model_graph(super::quality::checked(m.graph), m.weights)
            .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        let input = [2., -0.1, 0.05];
        let tensor = Tensor::from_f32(&[1, 3, 1], &input).unwrap();
        let out = session.run(&[("audio_hidden_states", &tensor)]).unwrap();
        let rms = |x: f32| x / (x * x + 1e-6).sqrt();
        for (got, x) in out[0].to_vec_f32().iter().zip(input) {
            let v = gain * rms(x.clamp(-0.2, 0.2));
            let v = (v / (1. + (-v).exp())).clamp(-0.2, 0.2);
            let y = x + rms(v) * 0.75 * 0.25;
            let want = if final_norm {
                2. * rms(y.clamp(-0.2, 0.2))
            } else {
                y
            };
            assert!((got - want).abs() < 5e-5, "{got} vs {want}");
        }
    }
}

#[test]
fn embedding_gemma2_causal_audio_conv_keeps_left_context_and_original_scalar_bounds() {
    use onnx_transformers_importer::import_embedding_gemma2_audio_conv_checkpoint;

    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let mut add = |name: &str, shape: &[usize], data: &[f32]| {
        weights.insert(
            name.to_owned(),
            SourceTensor {
                shape: shape.to_vec(),
                values: data.to_vec(),
            },
        );
    };
    add("linear_start.linear.weight", &[2, 1], &[1., 0.5]);
    add("linear_end.linear.weight", &[1, 1], &[2.]);
    add("pre_layer_norm.weight", &[1], &[1.]);
    add("conv_norm.weight", &[1], &[1.]);
    add("depthwise_conv1d.weight", &[1, 1, 2], &[0.75, -0.5]);
    for stem in ["linear_start", "linear_end"] {
        for (role, value) in [
            ("input_min", -0.7),
            ("input_max", 0.7),
            ("output_min", -0.9),
            ("output_max", 0.9),
        ] {
            add(&format!("{stem}.{role}"), &[], &[value]);
        }
    }
    let prefix = "audio_tower.layers.1.lconv1d.";
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({
            "model_type": "embedding_gemma2", "dtype": "float32",
            "audio_config": {"model_type": "gemma4_audio", "hidden_size": 1, "num_hidden_layers": 2,
                "conv_kernel_size": 2, "rms_norm_eps": 0.01, "gradient_clipping": 0.1, "use_clipped_linears": true}
        }),
        |key| Some(format!("{prefix}{key}")),
        &[("audio_tower.layers.0.foreign", &[1], &[1.])],
    );
    let import = |layer| {
        import_embedding_gemma2_audio_conv_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            layer,
        )
    };
    assert!(
        import(2)
            .err()
            .unwrap()
            .to_string()
            .contains("outside 0..2")
    );
    let m = import(1).unwrap();
    assert_eq!(m.graph.opset_import(""), Some(29));
    assert!(
        m.graph
            .nodes()
            .values()
            .all(|node| node.is_default_domain())
    );
    assert!(
        m.weights
            .named_initializer("audio_tower.layers.0.foreign")
            .is_none()
    );
    let bound = m
        .weights
        .named_initializer(&format!("{prefix}linear_start.input_max"))
        .unwrap();
    assert!(bound.weight().dims().is_empty());
    assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(m.graph), m.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let input = [2., -1., 0.5];
    let tensor = Tensor::from_f32(&[1, 3, 1], &input).unwrap();
    let out = session.run(&[("audio_hidden_states", &tensor)]).unwrap();
    assert_eq!(out[0].shape, [1, 3, 1]);
    let rms = |x: f32| x / (x * x + 0.01).sqrt();
    let sigmoid = |x: f32| (1. + (-x).exp()).recip();
    let gated = input.map(|x| {
        let n = rms(x).clamp(-0.7, 0.7);
        n * sigmoid(0.5 * n)
    });
    for (i, got) in out[0].to_vec_f32().iter().enumerate() {
        let prev = if i == 0 { 0. } else { gated[i - 1] };
        let conv = rms((0.75 * prev - 0.5 * gated[i]).clamp(-0.1, 0.1));
        let want = input[i] + (2. * (conv * sigmoid(conv)).clamp(-0.7, 0.7)).clamp(-0.9, 0.9);
        assert!((got - want).abs() < 5e-5, "{got} vs {want}");
    }
}

#[test]
fn embedding_gemma2_audio_readout_projects_and_packs_valid_rows_in_batch_order() {
    use nxrt_ir::DataType;
    use onnx_transformers_importer::import_embedding_gemma2_audio_readout_checkpoint;

    let root = tempfile::tempdir().unwrap();
    let weights = Weights::from([
        (
            "weight".into(),
            SourceTensor {
                shape: vec![2, 1],
                values: vec![2., -1.],
            },
        ),
        (
            "bias".into(),
            SourceTensor {
                shape: vec![2],
                values: vec![0.5, 1.],
            },
        ),
    ]);
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({
            "model_type": "embedding_gemma2", "dtype": "float32",
            "audio_config": {"model_type": "gemma4_audio", "hidden_size": 1, "output_proj_dims": 2}
        }),
        |key| Some(format!("audio_tower.output_proj.{key}")),
        &[("audio_tower.layers.0.foreign", &[1], &[1.])],
    );
    let m = import_embedding_gemma2_audio_readout_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!(m.graph.opset_import(""), Some(29));
    assert!(
        m.weights
            .named_initializer("audio_tower.layers.0.foreign")
            .is_none()
    );
    for key in weights.keys() {
        let bound = m
            .weights
            .named_initializer(&format!("audio_tower.output_proj.{key}"))
            .unwrap();
        assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
    }
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(m.graph), m.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let rows = Tensor::from_f32(&[2, 3, 1], &[1., 99., 2., 98., 3., 97.]).unwrap();
    for (mask, expected) in [
        ([1, 0, 1, 0, 1, 0], &[2.5, 0., 4.5, -1., 6.5, -2.][..]),
        ([0; 6], &[][..]),
    ] {
        let mask = Tensor::from_raw(DataType::Bool, vec![2, 3], &mask).unwrap();
        let out = session
            .run(&[
                ("audio_hidden_states", &rows),
                ("audio_attention_mask", &mask),
            ])
            .unwrap();
        assert_eq!(out[0].shape, [expected.len() / 2, 2]);
        assert_eq!(out[0].to_vec_f32(), expected);
    }
}

#[test]
fn embedding_gemma2_audio_stem_masks_before_striding_and_preserves_odd_length() {
    use nxrt_ir::DataType;
    use onnx_transformers_importer::import_embedding_gemma2_audio_stem_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let kernel = |len| {
        let mut values = vec![0.; len];
        values[4] = 1.;
        values
    };
    let weights: Weights = [
        ("layer0.conv.weight", vec![4, 1, 3, 3], kernel(36)),
        ("layer0.norm.weight", vec![4], vec![1.; 4]),
        ("layer1.conv.weight", vec![2, 4, 3, 3], kernel(72)),
        ("layer1.norm.weight", vec![2], vec![1.; 2]),
        ("input_proj_linear.weight", vec![1, 2], vec![2., 0.]),
    ]
    .into_iter()
    .map(|(key, shape, values)| (key.into(), SourceTensor { shape, values }))
    .collect();
    let prefix = "audio_tower.subsample_conv_projection.";
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({
            "model_type": "embedding_gemma2", "dtype": "float32",
            "audio_config": {"model_type": "gemma4_audio", "hidden_size": 1,
                "subsampling_conv_channels": [4,2], "rms_norm_eps": 0.01}
        }),
        |key| Some(format!("{prefix}{key}")),
        &[("audio_tower.output_proj.bias", &[1], &[1.])],
    );
    fs::write(
        root.path().join("preprocessor_config.json"),
        serde_json::to_vec(&json!({
            "feature_extractor_type": "Gemma4AudioFeatureExtractor", "feature_size": 4
        }))
        .unwrap(),
    )
    .unwrap();
    let m = import_embedding_gemma2_audio_stem_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!(m.mel_bins.get(), 4);
    assert_eq!(m.graph.opset_import(""), Some(29));
    let bound = m
        .weights
        .named_initializer(&format!("{prefix}layer0.conv.weight"))
        .unwrap();
    assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
    assert!(
        m.weights
            .named_initializer("audio_tower.output_proj.bias")
            .is_none()
    );
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(m.graph), m.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let mel = Tensor::from_f32(&[1, 9, 4], &[1.; 36]).unwrap();
    let keep = Tensor::from_raw(DataType::Bool, vec![1, 9], &[1, 1, 1, 1, 0, 1, 1, 1, 1]).unwrap();
    let out = session
        .run(&[("input_features", &mel), ("input_features_mask", &keep)])
        .unwrap();
    assert_eq!(out[0].shape, [1, 3, 1]);
    assert_eq!(out[1].as_bytes(), &[1, 0, 1]);
    let a = 0.75 / (0.1875f32 + 0.01).sqrt();
    let expected = a / (a * a * 0.25 + 0.01).sqrt();
    for (got, want) in out[0].to_vec_f32().iter().zip([expected, 0., expected]) {
        assert!((got - want).abs() < 5e-5, "{got} vs {want}");
    }
}

#[test]
fn embedding_gemma2_vision_encoder_matches_axial_attention_with_padded_keys() {
    use onnx_transformers_importer::{
        import_embedding_gemma2_vision_encoder_checkpoint,
        import_embedding_gemma2_vision_pool_checkpoint,
        import_embedding_gemma2_vision_stem_checkpoint,
        import_embedding_gemma2_vision_tower_checkpoint, import_gemma4_vision_checkpoint,
    };
    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let mut add = |key: &str, shape: &[usize], values: Vec<f32>| {
        weights.insert(
            format!("layers.0.{key}"),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    for norm in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    ] {
        add(&format!("{norm}.weight"), &[4], vec![1.; 4]);
    }
    // Two identical queries share one KV head. Averaging the heads keeps
    // the scalar oracle independent of how the graph represents GQA.
    for (role, rows, cols) in [
        ("q_proj", 8, 4),
        ("k_proj", 4, 4),
        ("v_proj", 4, 4),
        ("o_proj", 4, 8),
    ] {
        let scale = if cols == 8 { 0.5 } else { 1. };
        add(
            &format!("self_attn.{role}.linear.weight"),
            &[rows, cols],
            (0..rows * cols)
                .map(|i| if (i / cols) % 4 == i % 4 { scale } else { 0. })
                .collect(),
        );
    }
    for role in ["gate_proj", "up_proj", "down_proj"] {
        add(&format!("mlp.{role}.linear.weight"), &[4, 4], vec![0.; 16]);
    }
    let vision_config = json!({
        "model_type": "gemma4_vision", "hidden_size": 4, "intermediate_size": 4,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        "rope_parameters":{"rope_type":"axial","rope_theta":100.}, "rms_norm_eps": 0.001,
        "patch_size": 1, "position_embedding_size": 4, "pooling_kernel_size": 2
    });
    let projection = [1., 0., 0., 0., 1., 0., 0., 0., 1., 0.5, 0., 0.5];
    let position_table = [0.125; 32];
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({
            "model_type": "embedding_gemma2", "dtype": "float32",
            "vision_config": vision_config.clone()
        }),
        |key| Some(format!("vision_tower.encoder.{key}")),
        &[
            (
                "vision_tower.patch_embedder.input_proj.weight",
                &[4, 3],
                &projection,
            ),
            (
                "vision_tower.patch_embedder.position_embedding_table",
                &[2, 4, 4],
                &position_table,
            ),
            ("vision_tower.extra", &[1], &[1.]),
        ],
    );
    let m = import_embedding_gemma2_vision_encoder_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!(m.graph.opset_import(""), Some(29));
    let xy = [[0, 0], [1, 2], [-1, -1]];
    assert!(m.validate_inputs([1, 3, 4], &xy, 17).is_err());
    m.validate_inputs([1, 3, 4], &xy, 18).unwrap();
    assert!(
        m.weights
            .named_initializer("vision_tower.patch_embedder.input_proj.weight")
            .is_none()
    );
    let bound = m
        .weights
        .named_initializer("vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight")
        .unwrap();
    assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
    let count = |op: &str| m.graph.nodes().values().filter(|n| n.op_type == op).count();
    assert_eq!(count("RotaryEmbedding"), 4);
    assert_eq!(count("Attention"), 1);
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(m.graph), m.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let rows = [[1., 0., 1., 0.], [0., 1., 0., 1.], [9., 8., -7., 6.]];
    let input = Tensor::from_f32(&[1, 3, 4], &rows.concat()).unwrap();
    let ids: Vec<_> = xy.into_iter().flatten().collect();
    let ids = Tensor::from_i64(&[1, 3, 2], &ids).unwrap();
    let out = session
        .run(&[("patch_embeddings", &input), ("pixel_position_ids", &ids)])
        .unwrap();
    assert_eq!(out[0].shape, [1, 3, 4]);
    let norm = |x: [f32; 4]| {
        let denom = (x.iter().map(|a| a * a).sum::<f32>() * 0.25 + 0.001).sqrt();
        x.map(|a| a / denom)
    };
    let value = rows.map(|r| norm(norm(r)));
    let rotary: Vec<_> = value
        .iter()
        .zip(xy)
        .map(|(r, [x, y])| {
            let (sx, cx) = (x as f32).sin_cos();
            let (sy, cy) = (y as f32).sin_cos();
            [
                r[0] * cx - r[1] * sx,
                r[0] * sx + r[1] * cx,
                r[2] * cy - r[3] * sy,
                r[2] * sy + r[3] * cy,
            ]
        })
        .collect();
    for (q, got) in out[0].to_vec_f32().chunks_exact(4).enumerate() {
        let [a, b] = std::array::from_fn(|k| {
            rotary[q]
                .iter()
                .zip(rotary[k])
                .map(|(a, b)| a * b)
                .sum::<f32>()
                .exp()
        });
        let mixed = std::array::from_fn(|i| (a * value[0][i] + b * value[1][i]) / (a + b));
        for (i, z) in norm(mixed).into_iter().enumerate() {
            assert!((got[i] - rows[q][i] - z).abs() < 5e-5);
        }
    }

    // Keep the original per-product rounding path for narrow checkpoints.
    let narrow = tempfile::tempdir().unwrap();
    super::write_checkpoint_storage(
        narrow.path(),
        &weights,
        &json!({
            "model_type":"embedding_gemma2","dtype":"bfloat16","vision_config":vision_config.clone()
        }),
        |key| Some(format!("vision_tower.encoder.{key}")),
        &[],
        None,
        true,
    );
    let bf = import_embedding_gemma2_vision_encoder_checkpoint(
        narrow.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert!(
        bf.graph
            .nodes()
            .values()
            .all(|n| !matches!(n.op_type.as_str(), "RotaryEmbedding" | "Attention"))
    );
    let mut narrow_session = InferenceSession::builder()
        .model_graph(super::quality::checked(bf.graph), bf.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let bytes = rows
        .iter()
        .flatten()
        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
        .collect::<Vec<_>>();
    let input = Tensor::from_raw(nxrt_ir::DataType::BFloat16, vec![1, 3, 4], &bytes).unwrap();
    let actual = narrow_session
        .run(&[("patch_embeddings", &input), ("pixel_position_ids", &ids)])
        .unwrap();
    assert_eq!(actual[0].shape, [1, 3, 4]);
    for (pair, expected) in actual[0]
        .as_bytes()
        .chunks_exact(2)
        .zip(out[0].to_vec_f32())
    {
        let got = half::bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
        assert!(
            (got - expected).abs() < 0.05,
            "BF16 axial output {got}, expected {expected}"
        );
    }

    let options = ImportOptions::default();
    let admission = Arc::new(Admission);
    let tower =
        import_embedding_gemma2_vision_tower_checkpoint(root.path(), admission.clone(), options)
            .unwrap();
    let stem =
        import_embedding_gemma2_vision_stem_checkpoint(root.path(), admission, options).unwrap();
    let pool = import_embedding_gemma2_vision_pool_checkpoint(root.path(), options).unwrap();
    let xy = [[0, 0], [1, 0], [0, 1], [-1, -1]];
    assert!(tower.validate_inputs([1, 4, 3], &xy, 31, 4).is_err());
    assert!(tower.validate_inputs([1, 4, 3], &xy, 32, 3).is_err());
    assert!(tower.validate_inputs([1, 4, 4], &xy, 32, 4).is_err());
    tower.validate_inputs([1, 4, 3], &xy, 32, 4).unwrap();
    for key in [
        "vision_tower.patch_embedder.input_proj.weight",
        "vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
    ] {
        let bound = tower.weights.named_initializer(key).unwrap();
        assert!(
            tower
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
    }
    assert!(
        tower
            .weights
            .named_initializer("vision_tower.extra")
            .is_none()
    );
    let pixels = Tensor::from_f32(
        &[1, 4, 3],
        &[1., 0., 0.5, 0., 0.25, 1., 0.75, 0.5, 0., 1., 1., 1.],
    )
    .unwrap();
    let ids = Tensor::from_i64(&[1, 4, 2], &xy.concat()).unwrap();
    let run = |graph, weights, input_name, input: &Tensor| {
        InferenceSession::builder()
            .model_graph(super::quality::checked(graph), weights)
            .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap()
            .run(&[(input_name, input), ("pixel_position_ids", &ids)])
            .unwrap()
    };
    let patches = run(stem.graph, stem.weights, "pixel_values", &pixels);
    let encoded = session
        .run(&[
            ("patch_embeddings", &patches[0]),
            ("pixel_position_ids", &ids),
        ])
        .unwrap();
    let expected = run(
        pool.graph,
        Arc::new(nxrt_loader::WeightStore::default()),
        "patch_hidden_states",
        &encoded[0],
    );
    let actual = run(tower.graph, tower.weights, "pixel_values", &pixels);
    assert_eq!(actual[0].shape, [1, 4]);
    for (actual, expected) in actual[0].to_vec_f32().iter().zip(expected[0].to_vec_f32()) {
        assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
    }

    let standalone = tempfile::tempdir().unwrap();
    let mut config = vision_config;
    config["architectures"] = json!(["Gemma4VisionModel"]);
    config["standardize"] = json!(true);
    config["dtype"] = json!("float32");
    config["rope_parameters"] = json!({"rope_type":"default","rope_theta":100.});
    let bias = [1., 0., -1., 0.5];
    let scale = [0.5, 2., 3., 1.];
    write_mapped_checkpoint(
        standalone.path(),
        &weights,
        &config,
        |key| Some(format!("encoder.{key}")),
        &[
            ("patch_embedder.input_proj.weight", &[4, 3], &projection),
            (
                "patch_embedder.position_embedding_table",
                &[2, 4, 4],
                &position_table,
            ),
            ("std_bias", &[4], &bias),
            ("std_scale", &[4], &scale),
        ],
    );
    let model =
        import_gemma4_vision_checkpoint(standalone.path(), Arc::new(Admission), options).unwrap();
    assert!(model.validate_inputs([1, 4, 3], &xy, 32, 3).is_err());
    model.validate_inputs([1, 4, 3], &xy, 32, 4).unwrap();
    for key in [
        "std_bias",
        "std_scale",
        "encoder.layers.0.self_attn.q_proj.linear.weight",
    ] {
        let binding = model.weights.named_initializer(key).unwrap();
        assert!(
            model
                .weights
                .external_mmap_provenance(binding.weight())
                .is_some()
        );
    }
    let standardized = run(model.graph, model.weights, "pixel_values", &pixels);
    assert_eq!(standardized[0].shape, [1, 4]);
    for (i, got) in standardized[0].to_vec_f32().into_iter().enumerate() {
        let want = (expected[0].to_vec_f32()[i] - bias[i]) * scale[i];
        assert!((got - want).abs() < 4e-6, "{got} vs {want}");
    }

    let mut kernel_one = config.clone();
    kernel_one["pooling_kernel_size"] = json!(1);
    fs::write(
        standalone.path().join("config.json"),
        serde_json::to_vec(&kernel_one).unwrap(),
    )
    .unwrap();
    let model =
        import_gemma4_vision_checkpoint(standalone.path(), Arc::new(Admission), options).unwrap();
    let padded = [[3, 3], [-1, -1], [0, 2], [-1, -1]];
    let unpadded = [[3, 3], [0, 0], [0, 2], [1, 2]];
    let mut unit = InferenceSession::builder()
        .model_graph(
            super::quality::checked(model.graph.clone()),
            model.weights.clone(),
        )
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    for (positions, count) in [(padded, 2), (unpadded, 0)] {
        assert!(model.validate_inputs([1, 4, 3], &positions, 31, 0).is_err());
        model.validate_inputs([1, 4, 3], &positions, 32, 0).unwrap();
        let ids = Tensor::from_i64(&[1, 4, 2], &positions.concat()).unwrap();
        let out = unit
            .run(&[("pixel_values", &pixels), ("pixel_position_ids", &ids)])
            .unwrap();
        assert_eq!(out[0].shape, [count, 4]);
        let wanted = std::array::from_fn::<_, 4, _>(|i| -bias[i] * scale[i]);
        assert_eq!(out[0].to_vec_f32(), wanted.repeat(count));
    }

    let clipped = tempfile::tempdir().unwrap();
    config["standardize"] = json!(false);
    config["use_clipped_linears"] = json!(true);
    for role in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        let bounds = if role == "self_attn.o_proj" {
            [0.25, 0.25, -0.2, 0.2]
        } else {
            [
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY,
            ]
        };
        for (name, value) in ["input_min", "input_max", "output_min", "output_max"]
            .into_iter()
            .zip(bounds)
        {
            weights.insert(
                format!("layers.0.{role}.{name}"),
                SourceTensor {
                    shape: vec![],
                    values: vec![value],
                },
            );
        }
    }
    write_mapped_checkpoint(
        clipped.path(),
        &weights,
        &config,
        |key| Some(format!("encoder.{key}")),
        &[
            ("patch_embedder.input_proj.weight", &[4, 3], &projection),
            (
                "patch_embedder.position_embedding_table",
                &[2, 4, 4],
                &position_table,
            ),
        ],
    );
    let model = import_gemma4_vision_checkpoint(clipped.path(), Arc::new(Admission), options)
        .unwrap_or_else(|e| panic!("{e:#}"));
    for name in ["input_min", "input_max", "output_min", "output_max"] {
        let binding = model
            .weights
            .named_initializer(&format!("encoder.layers.0.self_attn.o_proj.{name}"))
            .unwrap();
        assert!(
            model
                .weights
                .external_mmap_provenance(binding.weight())
                .is_some()
        );
    }
    let clipped = run(model.graph, model.weights, "pixel_values", &pixels);
    let patches = patches[0].to_vec_f32();
    for (i, actual) in clipped[0].to_vec_f32().into_iter().enumerate() {
        let residual = norm([0.2; 4])[i];
        let expected = (0..3)
            .map(|row| patches[row * 4 + i] + residual)
            .sum::<f32>()
            * 0.5;
        assert!((actual - expected).abs() < 4e-6, "{actual} vs {expected}");
    }
}

#[test]
fn embedding_gemma2_patch_stem_combines_original_xy_tables_and_masks_pad_positions() {
    use onnx_transformers_importer::import_embedding_gemma2_vision_stem_checkpoint;

    let root = tempfile::tempdir().unwrap();
    let weights = Weights::from([
        (
            "input_proj.weight".into(),
            SourceTensor {
                shape: vec![2, 3],
                values: vec![1., -1., 0.5, 0., 1., 1.],
            },
        ),
        (
            "position_embedding_table".into(),
            SourceTensor {
                shape: vec![2, 2, 2],
                values: vec![1., 2., 3., 4., 10., 20., 30., 40.],
            },
        ),
    ]);
    let prefix = "vision_tower.patch_embedder.";
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({
            "model_type": "embedding_gemma2", "dtype": "float32",
            "vision_config": {"model_type": "gemma4_vision", "hidden_size": 2,
                "position_embedding_size": 2, "patch_size": 1}
        }),
        |key| Some(format!("{prefix}{key}")),
        &[("vision_tower.encoder.foreign", &[1], &[1.])],
    );
    let imported = import_embedding_gemma2_vision_stem_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!(imported.graph.opset_import(""), Some(29));
    assert!(
        imported
            .weights
            .named_initializer("vision_tower.encoder.foreign")
            .is_none()
    );
    for key in weights.keys() {
        let original = imported
            .weights
            .named_initializer(&format!("{prefix}{key}"))
            .unwrap();
        assert!(
            imported
                .weights
                .external_mmap_provenance(original.weight())
                .is_some()
        );
    }
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(imported.graph), imported.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let pixels = Tensor::from_f32(&[1, 3, 3], &[1., 0., 0.5, 0.5, 1., 0., 1., 0., 0.75]).unwrap();
    let xy = Tensor::from_i64(&[1, 3, 2], &[1, 0, 0, 1, -1, -1]).unwrap();
    let out = session
        .run(&[("pixel_values", &pixels), ("pixel_position_ids", &xy)])
        .unwrap();
    assert_eq!(out[0].shape, [1, 3, 2]);
    assert_eq!(out[0].to_vec_f32(), [15., 23., 29.5, 42., 2.25, -0.5]);
}

#[test]
fn embedding_gemma2_position_pool_packs_xy_groups_without_padded_values() {
    use onnx_transformers_importer::import_embedding_gemma2_vision_pool_checkpoint;
    let root = tempfile::tempdir().unwrap();
    fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "embedding_gemma2",
            "vision_config": {"model_type": "gemma4_vision", "hidden_size": 4, "dtype": "float32",
                "position_embedding_size": 8, "pooling_kernel_size": 2, "standardize": false}
        }))
        .unwrap(),
    )
    .unwrap();
    let m = import_embedding_gemma2_vision_pool_checkpoint(root.path(), ImportOptions::default())
        .unwrap();
    let xy = [
        [2, 1],
        [0, 0],
        [1, 0],
        [3, 0],
        [2, 0],
        [1, 1],
        [0, 1],
        [3, 1],
        [1, 0],
        [-1, -1],
        [0, 1],
        [0, 0],
        [-1, -1],
        [1, 1],
        [-1, -1],
        [-1, -1],
    ];
    assert!(m.validate_inputs([2, 8, 4], &xy, 31).is_err());
    m.validate_inputs([2, 8, 4], &xy, 32).unwrap();
    let mut bad = xy;
    bad[0] = [-1, 0];
    assert!(m.validate_inputs([2, 8, 4], &bad, 32).is_err());
    let mut session = InferenceSession::builder()
        .model_graph(
            super::quality::checked(m.graph),
            Arc::new(nxrt_loader::WeightStore::new()),
        )
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let coords: Vec<_> = xy.into_iter().flatten().collect();
    let coords = Tensor::from_i64(&[2, 8, 2], &coords).unwrap();
    let rows: Vec<_> = [
        10., 1., 2., 20., 30., 3., 4., 40., 1., 999., 1., 1., 999., 1., 999., 999.,
    ]
    .into_iter()
    .flat_map(|x| [x, -x, x * 2., x * 3.])
    .collect();
    let rows = Tensor::from_f32(&[2, 8, 4], &rows).unwrap();
    let out = session
        .run(&[
            ("patch_hidden_states", &rows),
            ("pixel_position_ids", &coords),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [3, 4]);
    assert_eq!(
        out[0].to_vec_f32(),
        [5., -5., 10., 15., 50., -50., 100., 150., 2., -2., 4., 6.]
    );
}

#[test]
fn embedding_gemma2_media_connector_rounds_normalized_rows_before_projection() {
    use half::bf16;
    use nxrt_ir::DataType;
    use onnx_transformers_importer::{
        EmbeddingGemma2Media, import_embedding_gemma2_media_projector_checkpoint,
    };

    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "embedding_gemma2", "architectures": ["EmbeddingGemma2Model"], "dtype": "bfloat16",
        "text_config": {"model_type": "embedding_gemma2_text", "hidden_size": 1},
        "vision_config": {"model_type": "gemma4_vision", "hidden_size": 2, "rms_norm_eps": 0.01},
        "audio_config": {"model_type": "gemma4_audio", "hidden_size": 2, "output_proj_dims": 3, "rms_norm_eps": 0.02}
    });
    let roles = [
        (
            "embed_audio.embedding_projection.weight",
            &[0.75, -0.5, 0.25][..],
        ),
        (
            "embed_vision.embedding_projection.weight",
            &[1., -0.125][..],
        ),
    ];
    let encode = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
            .collect()
    };
    let mut body = Vec::new();
    let mut header = serde_json::Map::new();
    for (key, row) in roles {
        let start = body.len();
        body.extend(encode(row));
        header.insert(
            key.into(),
            json!({"dtype":"BF16","shape":[1,row.len()],"data_offsets":[start,body.len()]}),
        );
    }
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    fs::write(
        root.path().join("model.safetensors"),
        [(header.len() as u64).to_le_bytes().to_vec(), header, body].concat(),
    )
    .unwrap();
    fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    for (i, media, eps, input) in [
        (0, EmbeddingGemma2Media::Audio, 0.02, &[1., -2., 0.5][..]),
        (1, EmbeddingGemma2Media::Vision, 0.01, &[2., -1.][..]),
    ] {
        let m = import_embedding_gemma2_media_projector_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            media,
        )
        .unwrap();
        assert_eq!(
            (m.dtype, m.input_width, m.output_width),
            (DataType::BFloat16, input.len(), 1)
        );
        let original = m.weights.named_initializer(roles[i].0).unwrap();
        assert!(
            m.weights
                .external_mmap_provenance(original.weight())
                .is_some()
        );
        assert!(m.weights.named_initializer(roles[1 - i].0).is_none());
        let mut session = InferenceSession::builder()
            .model_graph(super::quality::checked(m.graph), m.weights)
            .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
            .build()
            .unwrap();
        let tensor =
            Tensor::from_raw(DataType::BFloat16, vec![1, input.len()], &encode(input)).unwrap();
        let out = session.run(&[("media_features", &tensor)]).unwrap();
        let rms = (input.iter().map(|x| x * x).sum::<f32>() / input.len() as f32 + eps).sqrt();
        let expected: f32 = input
            .iter()
            .zip(roles[i].1)
            .map(|(&x, &w)| bf16::from_f32(x / rms).to_f32() * w)
            .sum();
        assert_eq!(out[0].shape, [1, 1]);
        assert_eq!(out[0].as_bytes(), &bf16::from_f32(expected).to_le_bytes());
    }
}

#[test]
fn embedding_gemma2_binds_parent_text_weights_and_executes_ple_projection() {
    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let mut add = |key: &str, shape: &[usize], values: &[f32]| {
        weights.insert(
            key.to_owned(),
            SourceTensor {
                shape: shape.to_vec(),
                values: values.to_vec(),
            },
        );
    };
    let vocab = [1., 2., -2., 0.5];
    add(
        "embed_tokens.weight",
        &[5, 2],
        &[1., 2., -2., 0.5, 9., 8., 7., 6., 5., 4.],
    );
    add(
        "ple.per_layer_model_projection.weight",
        &[2, 2],
        &[1., 0., 0., 1.],
    );
    add("ple.per_layer_projection_norm.weight", &[2], &[1., 1.]);
    for role in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "ple_block.post_per_layer_input_norm",
    ] {
        add(&format!("layers.0.{role}.weight"), &[2], &[1., 1.]);
    }
    for role in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        add(&format!("layers.0.{role}.weight"), &[2, 2], &[0.; 4]);
    }
    add(
        "layers.0.ple_block.per_layer_input_gate.weight",
        &[2, 2],
        &[1., 0., 0., 1.],
    );
    add(
        "layers.0.ple_block.per_layer_projection.weight",
        &[2, 2],
        &[0., 1., 1., 0.],
    );
    add("layers.0.layer_scalar", &[1], &[0.625]);
    add("norm.weight", &[2], &[1., 1.]);
    add(
        "embedding_projection.weight",
        &[2, 2],
        &[1., -0.5, 0.25, 1.],
    );
    let cfg = json!({
        "model_type": "embedding_gemma2", "architectures": ["EmbeddingGemma2Model"], "dtype": "float32",
        "image_token_id": 2, "video_token_id": 3, "audio_token_id": 4,
        "text_config": {
            "model_type": "embedding_gemma2_text", "hidden_size": 2, "intermediate_size": 2,
            "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
            "head_dim": 4, "vocab_size": 5, "max_position_embeddings": 8,
            "hidden_size_per_layer_input": 2, "embedding_dim": 2, "rms_norm_eps": 0.001,
            "sliding_window": 2, "layer_types": ["full_attention"], "per_layer_config": {"00": {"head_dim": 2}},
            "rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 1000000.}}
        }
    });
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &cfg,
        |key| Some(format!("language_model.{key}")),
        &[
            ("vision_tower.foreign", &[1], &[1.]),
            (
                "embed_vision.embedding_projection.weight",
                &[2, 2],
                &[0.; 4],
            ),
            ("embed_audio.embedding_projection.weight", &[2, 2], &[0.; 4]),
        ],
    );
    let m = import_encoder_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(m.model.graph.opset_import(""), Some(29));
    assert!(
        m.weights
            .named_initializer("vision_tower.foreign")
            .is_none()
    );
    let bound = m
        .weights
        .named_initializer("language_model.ple.per_layer_model_projection.weight")
        .unwrap();
    assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
    let mut session = InferenceSession::builder()
        .model_graph(super::quality::checked(m.model.graph), m.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let ids = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
    let mask = Tensor::from_i64(&[1, 2], &[1, 1]).unwrap();
    let out = session
        .run(&[("input_ids", &ids), ("attention_mask", &mask)])
        .unwrap();
    assert_eq!(out[0].shape, [1, 2, 2]);
    let rms = |[a, b]: [f32; 2]| {
        let d = ((a * a + b * b) * 0.5 + 0.001).sqrt();
        [a / d, b / d]
    };
    let gelu = |x: f32| 0.5 * x * (1. + (0.7978846 * (x + 0.044715 * x.powi(3))).tanh());
    let projected: Vec<_> = vocab
        .chunks_exact(2)
        .map(|row| {
            let x = [row[0] * 2f32.sqrt(), row[1] * 2f32.sqrt()];
            let [a, b] = rms([row[0], row[1]]);
            let [u, v] = rms([gelu(x[1]) * b, gelu(x[0]) * a]);
            let [a, b] = rms([(x[0] + u) * 0.625, (x[1] + v) * 0.625]);
            [a - 0.5 * b, 0.25 * a + b]
        })
        .collect();
    for (got, want) in out[0].to_vec_f32().iter().zip(projected.iter().flatten()) {
        assert!((got - want).abs() < 5e-5, "{got} vs {want}");
    }

    let write = |parts: &[&str], value: &serde_json::Value| {
        let path = parts
            .iter()
            .fold(root.path().to_owned(), |path, part| path.join(part));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
    };
    write(
        &["modules.json"],
        &json!([
            {"idx":0,"name":"0","path":"","type":"sentence_transformers.base.modules.transformer.Transformer"},
            {"idx":1,"name":"1","path":"1_Pooling","type":"sentence_transformers.sentence_transformer.modules.pooling.Pooling"},
            {"idx":2,"name":"2","path":"2_Normalize","type":"sentence_transformers.base.modules.normalize.Normalize"}
        ]),
    );
    write(
        &["1_Pooling", "config.json"],
        &json!({
            "embedding_dimension": 2, "pooling_mode": "mean", "include_prompt": true
        }),
    );
    write(
        &["2_Normalize", "config.json"],
        &json!({
            "module_input_name": "sentence_embedding", "module_output_name": "sentence_embedding"
        }),
    );
    let import_sentence = || {
        import_embedding_gemma2_sentence_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let m = import_sentence().unwrap();
    assert_eq!(m.model.output_name, "sentence_embedding");
    let mut sentence = InferenceSession::builder()
        .model_graph(super::quality::checked(m.model.graph), m.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    for bits in [[1, 1], [1, 0]] {
        let [x, y] = std::array::from_fn(|i| projected[0][i] + bits[1] as f32 * projected[1][i]);
        let width = x.hypot(y);
        let mask = Tensor::from_i64(&[1, 2], &bits).unwrap();
        let out = sentence
            .run(&[("input_ids", &ids), ("attention_mask", &mask)])
            .unwrap();
        assert_eq!(out[0].shape, [1, 2]);
        for (got, want) in out[0].to_vec_f32().iter().zip([x / width, y / width]) {
            assert!((got - want).abs() < 5e-5, "{got} vs {want}");
        }
    }
    check_media_sentence(root.path(), &mut sentence);
    write(
        &["1_Pooling", "config.json"],
        &json!({
            "embedding_dimension": 2, "pooling_mode": "max", "include_prompt": true
        }),
    );
    let err = import_sentence()
        .err()
        .expect("different pooling mode must not be ignored");
    assert!(format!("{err:#}").contains("requires mean pooling"));
}

fn check_media_sentence(root: &std::path::Path, sentence: &mut InferenceSession) {
    use onnx_transformers_importer::import_embedding_gemma2_media_sentence_checkpoint;
    let model = import_embedding_gemma2_media_sentence_checkpoint(
        root,
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert!(
        model
            .weights
            .named_initializer("embed_audio.embedding_projection.weight")
            .is_none()
    );
    let mut media = InferenceSession::builder()
        .model_graph(super::quality::checked(model.model.graph), model.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let scale = 2f32.sqrt();
    let first = Tensor::from_f32(&[1, 2], &[scale, 2. * scale]).unwrap();
    let second = Tensor::from_f32(&[1, 2], &[-2. * scale, 0.5 * scale]).unwrap();
    let empty = Tensor::from_f32(&[0, 2], &[]).unwrap();
    for (tokens, reference, image, video, audio) in [
        ([0, 2, 3, 4, 1], [0, 1, 0, 1, 1], &second, &first, &second),
        ([0, 0, 1, 4, 1], [0, 0, 1, 0, 1], &empty, &empty, &first),
    ] {
        let ids = Tensor::from_i64(&[1, 5], &tokens).unwrap();
        let reference = Tensor::from_i64(&[1, 5], &reference).unwrap();
        let mask = Tensor::from_i64(&[1, 5], &[1, 1, 1, 1, 1]).unwrap();
        let out = media
            .run(&[
                ("input_ids", &ids),
                ("attention_mask", &mask),
                ("image_features", image),
                ("video_features", video),
                ("audio_features", audio),
            ])
            .unwrap();
        let want = sentence
            .run(&[("input_ids", &reference), ("attention_mask", &mask)])
            .unwrap();
        assert_eq!(out[0].shape, [1, 2]);
        for (got, want) in out[0].to_vec_f32().iter().zip(want[0].to_vec_f32()) {
            assert!((got - want).abs() < 5e-5, "{got} vs {want}");
        }
    }
}
