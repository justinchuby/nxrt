use super::*;
use onnx_transformers_importer::import_cohere_asr_v2_subsampler_checkpoint;

#[test]
fn cohere_asr_v2_boundary_uses_subframe_order_and_masked_statistics() {
    use onnx_transformers_importer::import_cohere_asr_v2_boundary_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "cohere_asr_v2", "dtype": "bfloat16",
        "encoder_config": {"model_type": "cohere_asr_v2_encoder", "hidden_size": 1,
            "num_hidden_layers": 2, "num_mel_bins": 1, "subsampling_factor": 2,
            "subsampling_conv_channels": 1, "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2},
        "alignment_head_config": {"model_type": "cohere_asr_v2_alignment_head",
            "word_boundary_layer": 1, "hidden_size": 1, "kernel_size": 3, "word_boundary_dilations": [2]}
    });
    let tensors: Vec<_> = [
        ("enc_proj.weight", vec![1, 1], vec![1.]),
        ("enc_proj.bias", vec![1], vec![0.]),
        ("sub", vec![2, 1], vec![-1., 1.]),
        ("mel_proj.weight", vec![1, 1, 5], vec![0., 0., 0.5, 0., 0.]),
        ("mel_proj.bias", vec![1], vec![0.]),
        ("blocks.0.norm.weight", vec![1], vec![1.]),
        ("blocks.0.norm.bias", vec![1], vec![0.25]),
        ("blocks.0.conv.weight", vec![1, 1, 3], vec![0.5, 1., 2.]),
        ("blocks.0.conv.bias", vec![1], vec![0.]),
        ("blocks.0.pw.weight", vec![1, 1, 1], vec![1.]),
        ("blocks.0.pw.bias", vec![1], vec![0.]),
        ("out.weight", vec![2, 1, 1], vec![1., -2.]),
        ("out.bias", vec![2], vec![0.125, 0.25]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("aux_ctc.boundary_head.{key}"),
        shape,
        dtype: "BF16",
        bytes: voxtral_bf16_bytes(&data),
    })
    .collect();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let imported = import_cohere_asr_v2_boundary_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(imported.encoder_layer, 1);
    for t in tensors {
        let w = imported.weights.named_initializer(&t.name).unwrap();
        assert_eq!(imported.weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(imported.graph, imported.weights, "none");
    let state = Tensor::from_raw(
        DataType::BFloat16,
        vec![1, 1, 1],
        &voxtral_bf16_bytes(&[2.]),
    )
    .unwrap();
    let mut run = |mel: &[f32], valid| {
        let n = mel.len();
        let mel =
            Tensor::from_raw(DataType::BFloat16, vec![1, n, 1], &voxtral_bf16_bytes(mel)).unwrap();
        let keep = (0..n).map(|i| u8::from(i < valid)).collect::<Vec<_>>();
        let keep = Tensor::from_raw(DataType::Bool, vec![1, n], &keep).unwrap();
        native
            .run(&[
                ("hidden_states", &state),
                ("input_features", &mel),
                ("attention_mask", &keep),
            ])
            .unwrap()
    };
    let output = run(&[2., 4., -63.], 2);
    assert_eq!(output[0].shape, [1, 3, 2]);
    let short = run(&[2., 4.], 2);
    let x: [f32; 2] = [2., 5.];
    // Scalar GELU reference after normalization over the two valid frames.
    let expected = x
        .into_iter()
        .zip([-0.169_970_51, 1.117_935_3])
        .flat_map(|(x, gelu)| [x + gelu + 0.125, -2. * (x + gelu) + 0.25])
        .collect::<Vec<_>>();
    let actual = output[0].to_vec_f32();
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-4, "{a} vs {e}");
    }
    assert_eq!(&actual[4..], &[0., 0.]);
    assert_eq!(short[0].as_bytes(), &output[0].as_bytes()[..16]);
    assert_eq!(output[0].as_bytes(), run(&[2., 4., 31.], 2)[0].as_bytes());
    assert_eq!(run(&[2.], 1)[0].shape, [1, 1, 2]);
}

#[test]
fn cohere_asr_v2_decoder_replays_grouped_self_kv_with_fixed_encoder_memory() {
    use onnx_transformers_importer::import_cohere_asr_v2_decoder_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "cohere_asr_v2", "dtype": "bfloat16",
        "decoder_config": {"model_type": "cohere_asr_v2_decoder", "hidden_size": 4,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 2, "vocab_size": 3, "intermediate_size": 5, "max_position_embeddings": 16,
            "rope_parameters": {"rope_type":"default", "rope_theta":10000.0}}
    });
    let shapes = [
        ("embedding.token_embedding.weight", vec![3, 4]),
        ("final_norm.weight", vec![4]),
        ("layers.0.self_norm.weight", vec![4]),
        ("layers.0.cross_norm.weight", vec![4]),
        ("layers.0.ffn_norm.weight", vec![4]),
        ("layers.0.self_attention.q_proj.weight", vec![4, 4]),
        ("layers.0.self_attention.k_proj.weight", vec![2, 4]),
        ("layers.0.self_attention.v_proj.weight", vec![2, 4]),
        ("layers.0.self_attention.o_proj.weight", vec![4, 4]),
        ("layers.0.self_attention.q_norm.weight", vec![2]),
        ("layers.0.self_attention.k_norm.weight", vec![2]),
        ("layers.0.cross_attention.q_proj.weight", vec![4, 4]),
        ("layers.0.cross_attention.k_proj.weight", vec![4, 4]),
        ("layers.0.cross_attention.v_proj.weight", vec![4, 4]),
        ("layers.0.cross_attention.o_proj.weight", vec![4, 4]),
        ("layers.0.cross_attention.q_norm.weight", vec![2]),
        ("layers.0.cross_attention.k_norm.weight", vec![2]),
        ("layers.0.ffn.gate_proj.weight", vec![5, 4]),
        ("layers.0.ffn.up_proj.weight", vec![5, 4]),
        ("layers.0.ffn.down_proj.weight", vec![4, 5]),
    ];
    let tensors: Vec<_> = shapes
        .into_iter()
        .enumerate()
        .map(|(p, (name, shape))| {
            let data = (0..shape.iter().product::<usize>())
                .map(|i| {
                    let v = ((p * 3 + i * 5 + i / 3) % 17) as f32 / 16.;
                    if name.ends_with("norm.weight") {
                        0.5 + v
                    } else {
                        v - 0.5
                    }
                })
                .collect::<Vec<_>>();
            SourceTensor {
                name: format!("transf_decoder._decoder.{name}"),
                shape,
                dtype: "BF16",
                bytes: voxtral_bf16_bytes(&data),
            }
        })
        .collect();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (artifact, weights) = import_cohere_asr_v2_decoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for t in tensors {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let (graph, groups) = artifact.into_parts();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].update, Some(StateUpdate::Append));
    let mut native = session(graph, weights, "none");
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2]).unwrap();
    let mask = Tensor::from_raw(
        DataType::Int32,
        vec![1, 3],
        &[1i32, 1, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut run = |start, n: usize, memory: &[f32], key: &Tensor, value: &Tensor| {
        let ints = |v: &[i64]| {
            Tensor::from_raw(
                DataType::Int64,
                vec![1, n],
                &v.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let ids = ints(&[0, 1, 2][start..start + n]);
        let pos = ints(&[0, 1, 2][start..start + n]);
        let mem = Tensor::from_raw(
            DataType::BFloat16,
            vec![1, 3, 4],
            &voxtral_bf16_bytes(memory),
        )
        .unwrap();
        native
            .run(&[
                ("input_ids", &ids),
                ("position_ids", &pos),
                ("encoder_memory", &mem),
                ("output_attention_mask", &mask),
                ("past_key_values.0.key", key),
                ("past_key_values.0.value", value),
            ])
            .unwrap()
    };
    let mem = [
        0.5, 1., -0.25, 0.125, -0.5, 0.25, 1., -1., 31., -13., 21., 17.,
    ];
    let all = run(0, 3, &mem, &empty, &empty);
    assert_eq!(all[0].shape, [1, 3, 3]);
    assert_eq!(all[1].shape, [1, 1, 3, 2]);
    let first = run(0, 2, &mem, &empty, &empty);
    let next = run(2, 1, &mem, &first[1], &first[2]);
    assert_eq!(
        [first[0].as_bytes(), next[0].as_bytes()].concat(),
        all[0].as_bytes()
    );
    assert_eq!(next[1].as_bytes(), all[1].as_bytes());
    assert_eq!(next[2].as_bytes(), all[2].as_bytes());
    let mut changed = mem;
    changed[8..].fill(-61.);
    assert_eq!(
        run(0, 3, &changed, &empty, &empty)[0].as_bytes(),
        all[0].as_bytes()
    );
    changed[..8].fill(0.);
    assert_ne!(
        run(0, 3, &changed, &empty, &empty)[0].as_bytes(),
        all[0].as_bytes()
    );
}

#[test]
fn cohere_asr_v2_cross_attention_reads_projected_memory_and_int32_mask() {
    use onnx_transformers_importer::import_cohere_asr_v2_cross_attention_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "cohere_asr_v2", "dtype": "bfloat16",
        "decoder_config": {"model_type": "cohere_asr_v2_decoder", "hidden_size": 2,
            "num_hidden_layers": 1, "num_attention_heads": 1}
    });
    let tensors: Vec<_> = [
        ("q_proj.weight", vec![2, 2], vec![1., 0., 0., 1.]),
        ("k_proj.weight", vec![2, 2], vec![1., 0., 0., 1.]),
        ("v_proj.weight", vec![2, 2], vec![1., 0., 0., 1.]),
        ("o_proj.weight", vec![2, 2], vec![0., 1., -2., 0.]),
        ("q_norm.weight", vec![2], vec![0.75, 1.5]),
        ("k_norm.weight", vec![2], vec![1.25, 0.5]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("transf_decoder._decoder.layers.0.cross_attention.{key}"),
        shape,
        dtype: "BF16",
        bytes: voxtral_bf16_bytes(&data),
    })
    .collect();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (graph, weights) = import_cohere_asr_v2_cross_attention_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        0,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for t in tensors {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(graph, weights, "none");
    let bf = |x| half::bf16::from_f32(x).to_f32();
    let bf_tensor =
        |s, v: &[f32]| Tensor::from_raw(DataType::BFloat16, s, &voxtral_bf16_bytes(v)).unwrap();
    let query = bf_tensor(vec![1, 1, 2], &[1., 0.]);
    let bits = [1i32, 1, 0]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect::<Vec<_>>();
    let mask = Tensor::from_raw(DataType::Int32, vec![1, 3], &bits).unwrap();
    let mut run = |pad| {
        let mem = bf_tensor(vec![1, 3, 2], &[2., 0., 0., 3., pad, -pad]);
        native
            .run(&[
                ("hidden_states", &query),
                ("encoder_memory", &mem),
                ("output_attention_mask", &mask),
            ])
            .unwrap()
    };
    let a = run(31.);
    let b = run(-63.);
    let q = bf(bf(2f32.sqrt()) * 0.75);
    let k = bf(bf(2f32.sqrt()) * 1.25);
    let score = bf(bf(q * k) * 2f32.sqrt().recip());
    let denom = 1. + (-score).exp();
    let weighted = [
        bf(2. * bf(denom.recip())),
        bf(3. * bf((-score).exp() / denom)),
    ];
    assert_eq!(a[0].shape, [1, 1, 2]);
    assert_eq!(
        a[0].as_bytes(),
        voxtral_bf16_bytes(&[weighted[1], -2. * weighted[0]])
    );
    assert_eq!(a[0].as_bytes(), b[0].as_bytes());
}

#[test]
fn cohere_asr_v2_encoder_composes_biased_macaron_blocks_and_final_norm() {
    use onnx_transformers_importer::{
        import_cohere_asr_v2_alignment_encoder_checkpoint,
        import_cohere_asr_v2_boundary_checkpoint, import_cohere_asr_v2_encoder_checkpoint,
        import_cohere_asr_v2_projected_encoder_checkpoint,
        import_cohere_asr_v2_timestamp_encoder_checkpoint,
    };
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "cohere_asr_v2", "dtype": "bfloat16",
        "decoder_config": {"model_type": "cohere_asr_v2_decoder", "hidden_size": 3, "encoder_hidden_size": 2},
        "alignment_head_config": {"model_type": "cohere_asr_v2_alignment_head",
            "word_timestamp_layer": 0, "vocab_size": 3, "word_boundary_layer": 1,
            "hidden_size": 1, "kernel_size": 3, "word_boundary_dilations": [1]},
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder", "hidden_size": 2, "num_mel_bins": 2,
            "subsampling_factor": 2, "subsampling_conv_channels": 1,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_hidden_layers": 2, "num_attention_heads": 1, "conv_kernel_size": 3,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "intermediate_size": 1, "mlp_bias": true, "convolution_bias": true
        }
    });
    let mut tensors = Vec::new();
    let mut add = |key: String, shape: &[usize], data: &[f32]| {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        tensors.push(SourceTensor {
            name: format!("encoder.{key}"),
            shape: shape.to_vec(),
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(data),
        });
    };
    for (key, shape, data) in [
        ("pre_encode.conv.0.weight", vec![1, 1, 3, 3], vec![0.; 9]),
        ("pre_encode.conv.0.bias", vec![1], vec![0.]),
        ("pre_encode.out.weight", vec![2, 1], vec![0.; 2]),
        ("pre_encode.out.bias", vec![2], vec![1., -0.5]),
        ("final_norm.weight", vec![2], vec![1.5, 0.75]),
    ] {
        add(key.into(), &shape, &data);
    }
    for i in 0..2 {
        let mut role =
            |key, shape: &[usize], data: &[f32]| add(format!("layers.{i}.{key}"), shape, data);
        for (key, shape, data) in [
            ("conv.pointwise_conv1.weight", vec![4, 2, 1], vec![0.; 8]),
            ("conv.pointwise_conv1.bias", vec![4], vec![0.; 4]),
            ("conv.depthwise_conv.weight", vec![2, 1, 3], vec![0.; 6]),
            ("conv.depthwise_conv.bias", vec![2], vec![0.; 2]),
            ("conv.pointwise_conv2.weight", vec![2, 2, 1], vec![0.; 4]),
            ("conv.pointwise_conv2.bias", vec![2], vec![0.25, -0.25]),
            ("conv.batch_norm.weight", vec![2], vec![1.; 2]),
            ("conv.batch_norm.bias", vec![2], vec![0.; 2]),
            ("conv.batch_norm.running_mean", vec![2], vec![0.; 2]),
            ("conv.batch_norm.running_var", vec![2], vec![1.; 2]),
            ("self_attn.linear_q.weight", vec![2, 2], vec![0.; 4]),
            ("self_attn.linear_k.weight", vec![2, 2], vec![0.; 4]),
            ("self_attn.linear_v.weight", vec![2, 2], vec![0.; 4]),
            ("self_attn.linear_out.weight", vec![2, 2], vec![0.; 4]),
            ("self_attn.linear_out.bias", vec![2], vec![0.125, 0.5]),
            ("self_attn.q_norm.weight", vec![2], vec![1.; 2]),
            ("self_attn.k_norm.weight", vec![2], vec![1.; 2]),
            ("norm_feed_forward1.weight", vec![2], vec![1.; 2]),
            ("norm_feed_forward2.weight", vec![2], vec![1.; 2]),
            ("norm_self_att.weight", vec![2], vec![1.; 2]),
            ("norm_conv.weight", vec![2], vec![1.; 2]),
        ] {
            role(key, &shape, &data);
        }
        for n in [1, 2] {
            for (suffix, shape, data) in [
                ("gate_proj.weight", vec![1, 2], vec![0.5, -0.25]),
                ("gate_proj.bias", vec![1], vec![0.25]),
                ("up_proj.weight", vec![1, 2], vec![0.25, 0.5]),
                ("up_proj.bias", vec![1], vec![0.5]),
                ("down_proj.weight", vec![2, 1], vec![1., -0.5]),
                ("down_proj.bias", vec![2], vec![-0.125, 0.25]),
            ] {
                add(
                    format!("layers.{i}.feed_forward{n}.{suffix}"),
                    &shape,
                    &data,
                );
            }
        }
    }
    let n_encoder = tensors.len();
    let timestamp = "aux_ctc.heads.0.net.1.";
    for (role, shape, data) in [
        ("weight", vec![3, 2, 1], vec![1., -1., 0., 2., 0.5, 0.25]),
        ("bias", vec![3], vec![0.125, 0.25, -0.5]),
    ] {
        tensors.push(SourceTensor {
            name: format!("{timestamp}{role}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&data),
        });
    }
    let bridge = "transf_decoder._decoder.encoder_bridge.weight";
    for (role, shape, data) in [
        ("enc_proj.weight", vec![1, 2], vec![1., -0.5]),
        ("enc_proj.bias", vec![1], vec![0.125]),
        ("sub", vec![2, 1], vec![-0.5, 0.5]),
        ("mel_proj.weight", vec![1, 2, 5], vec![0.; 10]),
        ("mel_proj.bias", vec![1], vec![0.]),
        ("blocks.0.norm.weight", vec![1], vec![1.]),
        ("blocks.0.norm.bias", vec![1], vec![0.]),
        ("blocks.0.conv.weight", vec![1, 1, 3], vec![0.5, 1., 0.5]),
        ("blocks.0.conv.bias", vec![1], vec![0.]),
        ("blocks.0.pw.weight", vec![1, 1, 1], vec![1.]),
        ("blocks.0.pw.bias", vec![1], vec![0.]),
        ("out.weight", vec![2, 1, 1], vec![1., -2.]),
        ("out.bias", vec![2], vec![0.125, 0.25]),
    ] {
        tensors.push(SourceTensor {
            name: format!("aux_ctc.boundary_head.{role}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&data),
        });
    }
    let bridge_bytes = voxtral_bf16_bytes(&[1., 0., 0., -2., 0.5, 0.25]);
    tensors.push(SourceTensor {
        name: bridge.into(),
        shape: vec![3, 2],
        dtype: "BF16",
        bytes: bridge_bytes.clone(),
    });
    write_checkpoint(root.path(), &cfg, &tensors, false);
    let (graph, weights) = import_cohere_asr_v2_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(weights.named_initializer(bridge).is_none());
    for t in &tensors[..n_encoder] {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(graph, weights, "none");
    let mel = Tensor::zeros(DataType::BFloat16, vec![1, 4, 2]).unwrap();
    let keep = Tensor::from_raw(DataType::Bool, vec![1, 4], &[1, 1, 0, 0]).unwrap();
    let y = native
        .run(&[("input_features", &mel), ("attention_mask", &keep)])
        .unwrap();
    let standalone = tempfile::tempdir().unwrap();
    let mut bare_config = cfg["encoder_config"].clone();
    bare_config["architectures"] = json!(["CohereAsrV2Encoder"]);
    bare_config["dtype"] = json!("bfloat16");
    let bare_tensors = tensors[..n_encoder]
        .iter()
        .map(|tensor| SourceTensor {
            name: tensor
                .name
                .strip_prefix("encoder.")
                .unwrap()
                .replace("pre_encode.conv.", "subsampler.layers.")
                .replace("pre_encode.out.", "subsampler.linear.")
                .replace("final_norm.", "out_norm.")
                .replace(".self_attn.linear_q.", ".self_attn.q_proj.")
                .replace(".self_attn.linear_k.", ".self_attn.k_proj.")
                .replace(".self_attn.linear_v.", ".self_attn.v_proj.")
                .replace(".self_attn.linear_out.", ".self_attn.o_proj.")
                .replace(".conv.batch_norm.", ".conv.norm."),
            shape: tensor.shape.clone(),
            dtype: tensor.dtype,
            bytes: tensor.bytes.clone(),
        })
        .collect::<Vec<_>>();
    write_checkpoint(standalone.path(), &bare_config, &bare_tensors, false);
    let (graph, weights) = import_cohere_asr_v2_encoder_checkpoint(
        standalone.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for tensor in &bare_tensors {
        let weight = weights.named_initializer(&tensor.name).unwrap();
        assert_eq!(weights.bytes(weight.weight()).unwrap(), tensor.bytes);
    }
    let actual = session(graph, weights, "none")
        .run(&[("input_features", &mel), ("attention_mask", &keep)])
        .unwrap();
    assert_eq!(actual.len(), y.len());
    for (actual, expected) in actual.iter().zip(&y) {
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.dtype, expected.dtype);
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    let Err(error) = import_cohere_asr_v2_projected_encoder_checkpoint(
        standalone.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    ) else {
        panic!("projected encoder accepted a standalone checkpoint without a bridge");
    };
    assert!(
        error
            .to_string()
            .contains("require the original cohere_asr_v2 parent")
    );
    let bf = |x| half::bf16::from_f32(x).to_f32();
    let norm = |[a, b]: [f32; 2]| {
        let inv = ((a * a + b * b) * 0.5 + 2.441_406_2e-10).sqrt().recip();
        [bf(a * inv), bf(b * inv)]
    };
    let ffn = |x: [f32; 2]| {
        let [a, b] = norm(x);
        let gate = bf(0.5 * a - 0.25 * b + 0.25);
        let up = bf(0.25 * a + 0.5 * b + 0.5);
        let act = bf(gate / (1. + (-gate).exp()));
        let p = bf(act * up);
        [
            bf(x[0] + bf(0.5 * bf(p - 0.125))),
            bf(x[1] + bf(0.5 * bf(-0.5 * p + 0.25))),
        ]
    };
    let mut x = [1., -0.5];
    let layer = |mut x: [f32; 2]| {
        x = ffn(x);
        x = [bf(x[0] + 0.125), bf(x[1] + 0.5)];
        x = [bf(x[0] + 0.25), bf(x[1] - 0.25)];
        ffn(x)
    };
    let tap = layer(x);
    x = layer(tap);
    let [a, b] = norm(x);
    assert_eq!(y[0].shape, [1, 2, 2]);
    assert_eq!(
        y[0].as_bytes(),
        voxtral_bf16_bytes(&[a * 1.5, b * 0.75, a * 1.5, b * 0.75])
    );
    assert_eq!(y[1].dtype, DataType::Int32);
    assert_eq!(y[1].as_bytes(), [1, 0, 0, 0, 0, 0, 0, 0]);
    let (graph, weights) = import_cohere_asr_v2_projected_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let weight = weights.named_initializer(bridge).unwrap();
    assert_eq!(weights.bytes(weight.weight()).unwrap(), bridge_bytes);
    let mut native = session(graph, weights, "none");
    let projected = native
        .run(&[("input_features", &mel), ("attention_mask", &keep)])
        .unwrap();
    assert_eq!(projected[0].as_bytes(), y[0].as_bytes());
    assert_eq!(projected[1].as_bytes(), y[1].as_bytes());
    let a = bf(a * 1.5);
    let b = bf(b * 0.75);
    let row = [a, -2. * b, 0.5 * a + 0.25 * b];
    assert_eq!(projected[2].shape, [1, 2, 3]);
    assert_eq!(projected[2].as_bytes(), voxtral_bf16_bytes(&row.repeat(2)));

    let (graph, weights) = import_cohere_asr_v2_timestamp_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for t in &tensors[n_encoder..n_encoder + 2] {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(graph, weights, "none");
    let logits = native
        .run(&[("input_features", &mel), ("attention_mask", &keep)])
        .unwrap();
    assert_eq!(logits[0].as_bytes(), y[0].as_bytes());
    assert_eq!(logits[1].as_bytes(), y[1].as_bytes());
    assert_eq!(logits[2].shape, [1, 2, 3]);
    assert_eq!(logits[2].dtype, DataType::Float32);
    let [a, b] = tap;
    let row = [a - b + 0.125, 2. * b + 0.25, 0.5 * a + 0.25 * b - 0.5];
    assert_eq!(logits[2].to_vec_f32(), row.repeat(2));

    let options = ImportOptions::default();
    let admission = Arc::new(Admission::default());
    let boundary =
        import_cohere_asr_v2_boundary_checkpoint(root.path(), admission.clone(), options).unwrap();
    let tapped = Tensor::from_raw(
        DataType::BFloat16,
        vec![1, 2, 2],
        &voxtral_bf16_bytes(&x.repeat(2)),
    )
    .unwrap();
    let expected = session(boundary.graph, boundary.weights, "none")
        .run(&[
            ("hidden_states", &tapped),
            ("input_features", &mel),
            ("attention_mask", &keep),
        ])
        .unwrap();
    let (graph, weights) =
        import_cohere_asr_v2_alignment_encoder_checkpoint(root.path(), admission, options)
            .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(weights.named_initializer(bridge).is_none());
    let composed = session(graph, weights, "none")
        .run(&[("input_features", &mel), ("attention_mask", &keep)])
        .unwrap();
    assert_eq!(composed.len(), 4);
    for (actual, expected) in composed.iter().zip(logits.iter().chain(&expected)) {
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.dtype, expected.dtype);
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
    assert_eq!(&composed[3].to_vec_f32()[4..], &[0.; 4]);
}

#[test]
fn cohere_asr_v2_attention_matches_bidirectional_bf16_reference() {
    use onnx_transformers_importer::import_cohere_asr_v2_attention_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "cohere_asr_v2", "dtype": "bfloat16",
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder", "hidden_size": 2, "num_mel_bins": 4,
            "subsampling_factor": 4, "subsampling_conv_channels": 1,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_hidden_layers": 1, "num_attention_heads": 1,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "attention_bias": false, "attention_output_bias": true, "qk_norm": true
        }
    });
    let identity = vec![1., 0., 0., 1.];
    let tensors: Vec<_> = [
        ("linear_q.weight", vec![2, 2], identity.clone()),
        ("linear_k.weight", vec![2, 2], identity.clone()),
        ("linear_v.weight", vec![2, 2], identity.clone()),
        ("linear_out.weight", vec![2, 2], identity),
        ("linear_out.bias", vec![2], vec![0.125, -0.25]),
        ("q_norm.weight", vec![2], vec![0.75, 1.5]),
        ("k_norm.weight", vec![2], vec![1.25, 0.5]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("encoder.layers.0.self_attn.{key}"),
        shape,
        dtype: "BF16",
        bytes: voxtral_bf16_bytes(&data),
    })
    .collect();
    write_checkpoint(root.path(), &cfg, &tensors, false);
    let (graph, weights) = import_cohere_asr_v2_attention_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        0,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for t in tensors {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(graph, weights, "none");
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 3], &[1, 1, 0]).unwrap();
    let mut run = |pad: [f32; 2]| {
        let rows = [1., 0., 0., 2., pad[0], pad[1]];
        let hidden = Tensor::from_raw(
            DataType::BFloat16,
            vec![1, 3, 2],
            &voxtral_bf16_bytes(&rows),
        )
        .unwrap();
        native
            .run(&[("hidden_states", &hidden), ("attention_mask", &mask)])
            .unwrap()
    };
    let a = run([31., -13.]);
    let b = run([-63., 29.]);
    let round = |x| half::bf16::from_f32(x).to_f32();
    let rows = [[1f32, 0.], [0., 2.]];
    let project = |[a, b]: [f32; 2], [s, t]: [f32; 2], pos: usize| {
        let inv = ((a * a + b * b) * 0.5 + 2.441_406_2e-10).sqrt().recip();
        let x = round(round(a * inv) * s);
        let y = round(round(b * inv) * t);
        let (sin, cos) = (pos as f32).sin_cos();
        [
            round(round(x * round(cos)) - round(y * round(sin))),
            round(round(y * round(cos)) + round(x * round(sin))),
        ]
    };
    let expected = (0..2)
        .flat_map(|i| {
            let q = project(rows[i], [0.75, 1.5], i);
            let scores = [0, 1].map(|j| {
                let k = project(rows[j], [1.25, 0.5], j);
                round(round(q[0] * k[0] + q[1] * k[1]) * 2f32.sqrt().recip())
            });
            let e = scores.map(|x| (x - scores[0].max(scores[1])).exp());
            let sum = e[0] + e[1];
            [
                round(e[0] / sum) + 0.125,
                round(2. * round(e[1] / sum)) - 0.25,
            ]
        })
        .collect::<Vec<_>>();
    assert_eq!(a[0].shape, [1, 3, 2]);
    assert_eq!(&a[0].as_bytes()[..8], voxtral_bf16_bytes(&expected));
    assert_eq!(&a[0].as_bytes()[..8], &b[0].as_bytes()[..8]);
}

#[test]
fn cohere_asr_v2_convolution_masks_glu_before_depthwise_and_uses_running_statistics() {
    use onnx_transformers_importer::import_cohere_asr_v2_convolution_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "cohere_asr_v2", "dtype": "bfloat16",
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder", "hidden_size": 1, "num_mel_bins": 4,
            "subsampling_factor": 4, "subsampling_conv_channels": 1,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_hidden_layers": 1, "conv_kernel_size": 3, "convolution_bias": true
        }
    });
    let mut tensors: Vec<_> = [
        ("pointwise_conv1.weight", vec![2, 1, 1], vec![1., 0.]),
        ("pointwise_conv1.bias", vec![2], vec![0.5, 0.]),
        ("depthwise_conv.weight", vec![1, 1, 3], vec![0.5, 1., 0.25]),
        ("depthwise_conv.bias", vec![1], vec![0.125]),
        ("pointwise_conv2.weight", vec![1, 1, 1], vec![-2.]),
        ("pointwise_conv2.bias", vec![1], vec![0.25]),
        ("batch_norm.weight", vec![1], vec![1.5]),
        ("batch_norm.bias", vec![1], vec![0.25]),
        ("batch_norm.running_mean", vec![1], vec![0.375]),
        ("batch_norm.running_var", vec![1], vec![4.]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("encoder.layers.0.conv.{key}"),
        shape,
        dtype: "BF16",
        bytes: voxtral_bf16_bytes(&data),
    })
    .collect();
    let counter = "encoder.layers.0.conv.batch_norm.num_batches_tracked";
    tensors.push(SourceTensor {
        name: counter.into(),
        shape: vec![],
        dtype: "I64",
        bytes: 7i64.to_le_bytes().to_vec(),
    });
    write_checkpoint(root.path(), &cfg, &tensors, false);
    let (graph, weights) = import_cohere_asr_v2_convolution_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        0,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(weights.named_initializer(counter).is_none());
    for t in &tensors[..10] {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(graph, weights, "none");
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 3], &[1, 1, 0]).unwrap();
    let mut run = |pad| {
        let hidden = Tensor::from_raw(
            DataType::BFloat16,
            vec![1, 3, 1],
            &voxtral_bf16_bytes(&[1., -1.5, pad]),
        )
        .unwrap();
        native
            .run(&[("hidden_states", &hidden), ("attention_mask", &mask)])
            .unwrap()
    };
    let a = run(31.);
    let b = run(-63.);
    assert_eq!(a[0].shape, [1, 3, 1]);
    assert_eq!(a[0].as_bytes(), b[0].as_bytes());
    let round = |x| half::bf16::from_f32(x).to_f32();
    let expected = [0.75f32, 0., -0.125].map(|x| {
        let y = round((x - 0.375) * 1.5 / (4f32 + 1e-5).sqrt() + 0.25);
        let z = round(y / (1. + (-y).exp()));
        round(-2. * z + 0.25)
    });
    assert_eq!(a[0].as_bytes(), voxtral_bf16_bytes(&expected));
}

#[test]
fn cohere_asr_v2_subsampler_preserves_bf16_and_masks_each_stage() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "cohere_asr_v2", "dtype": "bfloat16",
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder", "hidden_size": 2, "num_mel_bins": 4,
            "subsampling_factor": 4, "subsampling_conv_channels": 1,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "subsampling_act": "silu"
        }
    });
    let tensors: Vec<_> = [
        ("conv.0.weight", vec![1, 1, 3, 3], vec![0.125; 9]),
        ("conv.0.bias", vec![1], vec![0.5]),
        ("conv.2.weight", vec![1, 1, 3, 3], vec![0.25; 9]),
        ("conv.2.bias", vec![1], vec![0.125]),
        ("conv.3.weight", vec![1, 1, 1, 1], vec![1.]),
        ("conv.3.bias", vec![1], vec![0.5]),
        ("out.weight", vec![2, 1], vec![1., -2.]),
        ("out.bias", vec![2], vec![0.25, -0.5]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("encoder.pre_encode.{key}"),
        shape,
        dtype: "BF16",
        bytes: voxtral_bf16_bytes(&data),
    })
    .collect();
    write_checkpoint(root.path(), &cfg, &tensors, false);
    let (graph, weights) = import_cohere_asr_v2_subsampler_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for t in tensors {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(graph, weights, "none");
    let mut run = |mel: &[f32], mask: &[u8]| {
        let n = mask.len();
        let mel =
            Tensor::from_raw(DataType::BFloat16, vec![1, n, 4], &voxtral_bf16_bytes(mel)).unwrap();
        let mask = Tensor::from_raw(DataType::Bool, vec![1, n], mask).unwrap();
        native
            .run(&[("input_features", &mel), ("attention_mask", &mask)])
            .unwrap()
    };
    let valid = [1.; 8];
    let short = run(&valid, &[1, 1]);
    let padded = [valid.as_slice(), &[37.; 24]].concat();
    let long = run(&padded, &[1, 1, 0, 0, 0, 0, 0, 0]);
    let round = |x| half::bf16::from_f32(x).to_f32();
    let silu = |x: f32| round(x / (1. + (-x).exp()));
    let stem = [silu(1.), silu(1.25)];
    let spatial = round(stem.into_iter().sum::<f32>() * 0.25 + 0.125);
    let activated = silu(round(spatial + 0.5));
    let expected = voxtral_bf16_bytes(&[activated + 0.25, -2. * activated - 0.5]);
    assert_eq!(short[0].as_bytes(), expected);
    assert_eq!(long[0].shape, [1, 2, 2]);
    assert_eq!(&long[0].as_bytes()[..4], short[0].as_bytes());
    assert_eq!(&long[0].as_bytes()[4..], voxtral_bf16_bytes(&[0.25, -0.5]));
    assert_eq!(long[1].as_bytes(), [1, 0]);
}

#[test]
#[ignore = "requires a local original checkpoint in NXRT_ASR_CHECKPOINT"]
fn cohere_asr_v2_full_package() -> anyhow::Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("NXRT_ASR_CHECKPOINT")?);
    let model = onnx_transformers_importer::import_cohere_asr_v2_checkpoint(
        &dir,
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )?;
    for (_, component) in model.components() {
        quality::assert_clean(component.component().graph());
    }
    let tmp = tempfile::tempdir()?;
    let path = std::env::var_os("NXRT_ASR_OUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| tmp.path().join("package"));
    use nxrt_engine::transcription::paired::SpeechModel;
    let probe = |mut speech: SpeechModel| -> anyhow::Result<_> {
        let frames = vec![0.; 32 * speech.profile().frontend.feature_size];
        let first = speech.encode_features(&frames)?;
        let second = speech.encode_features(&frames)?;
        let mut a = speech.start(&first, None, None)?;
        let mut b = speech.start(&second, None, None)?;
        let mut retry = speech.start(&first, None, None)?;
        let token = speech.step(&mut a)?;
        assert_eq!(speech.step(&mut b)?, token);
        assert_eq!(speech.step(&mut retry)?, token);
        assert_eq!(speech.step(&mut a)?, speech.step(&mut retry)?);
        Ok((a.tokens().to_vec(), a.stop(), speech.text(&a)?))
    };
    let mut disabled = nxrt_engine::EngineConfig::default();
    disabled
        .disabled_workflow_drivers
        .insert("pkg.nxrt.speech.encoder_decoder@1".into());
    assert!(SpeechModel::from_product(&model, "speech", disabled).is_err());
    let expected = probe(SpeechModel::from_product(
        &model,
        "speech",
        Default::default(),
    )?)?;
    nxrt_model_io::program::write(
        &model,
        &path,
        nxrt_model_io::ModelFormat::for_path(std::path::Path::new("encoder.onnx")),
        nxrt_model_io::WeightExport::External,
    )?;
    drop(model);
    let reopened =
        nxrt_engine::application::InspectedModel::discover_speech(&path, &Default::default())?
            .expect("speech selection")
            .prepare_speech()?;
    assert_eq!(probe(reopened)?, expected);
    Ok(())
}

#[test]
#[ignore = "requires an exported speech program and 16 kHz speech sample directory"]
fn cohere_asr_v2_speech_run() -> anyhow::Result<()> {
    let path = std::path::PathBuf::from(std::env::var("NXRT_SPEECH")?);
    let mut model = nxrt_engine::application::InspectedModel::inspect(&path, Default::default())?
        .prepare_speech()?;
    use nxrt_preprocess::audio::{AudioDecodeLimits, decode_audio};
    let samples = std::path::PathBuf::from(std::env::var("NXRT_SAMPLE")?);
    for (language, expected) in [("en", "yellow lamps"), ("zh", "研究"), ("ja", "看板")] {
        let wav = decode_audio(
            &std::fs::read(samples.join(format!("{language}.wav")))?,
            AudioDecodeLimits::APPLICATION_POLICY,
        )?;
        let audio = model.encode(&wav.samples, wav.sample_rate)?;
        assert!(model.start(&audio, Some("unknown"), None).is_err());
        assert!(model.start(&audio, None, Some("unknown")).is_err());
        let mut c = model.transcribe(&audio, None, None)?;
        assert_eq!(
            c.stop(),
            Some(nxrt_engine::transcription::paired::Stop::End)
        );
        assert!(model.step(&mut c)?.is_none());
        let text = model.text(&c)?;
        let times = model.timestamps(&c)?;
        eprintln!(
            "{language} {:?} {text} {:?} {:?}",
            c.stop(),
            times.first(),
            times.last()
        );
        assert!(text.contains(expected));
        assert!(
            !times.is_empty()
                && times
                    .windows(2)
                    .all(|w| w[0].milliseconds.end <= w[1].milliseconds.start)
        );
        let mut retry = model.start(&audio, Some(language), Some("clean"))?;
        assert!(model.step(&mut retry)?.is_some());
        assert_eq!(model.text(&c)?, text);
        let mut replay = model.start(&audio, None, None)?;
        assert_eq!(model.step(&mut replay)?, c.tokens().first().copied());
        let options = nxrt_engine::transcription::paired::SpeechOptions {
            language: None,
            mode: None,
            timing: true,
            resample: false,
            max_window_samples: (model.profile().frontend.max_audio_clip_s
                * wav.sample_rate as usize)
                .try_into()?,
        };
        let origin = 12345;
        if std::env::var_os("NXRT_SPEECH_TRACE").is_some() {
            let units = times
                .iter()
                .map(|unit| {
                    json!({
                        "text":unit.text, "start":origin + unit.samples.start as u64,
                        "end":origin + unit.samples.end as u64,
                    })
                })
                .collect::<Vec<_>>();
            let record = json!({
                "locale":language, "text":text, "stop":"end", "units":units,
                "origin":origin, "end":origin + wav.samples.len() as u64,
                "rate":wav.sample_rate,
            });
            eprintln!("NXRT_SPEECH_TRACE {record}");
        }
        assert!(model.stream(origin, 0, options).is_err());
        assert!(model.stream(origin, 48000, options).is_err());
        if language == "en" {
            let mut pcm = wav.samples.iter().flat_map(|s| [*s; 3]).collect::<Vec<_>>();
            pcm.push(0.);
            let mut previous = None;
            for width in [pcm.len(), 811] {
                let mut stream = model.stream(
                    origin,
                    48000,
                    nxrt_engine::transcription::paired::SpeechOptions {
                        resample: true,
                        ..options
                    },
                )?;
                for (i, chunk) in pcm.chunks(width).enumerate() {
                    stream.push(
                        origin + (i * width) as u64,
                        chunk,
                        || Ok(()),
                        |_| anyhow::bail!("early resampled output"),
                    )?;
                }
                let mut windows = Vec::new();
                stream.finish(
                    || Ok(()),
                    |w| {
                        windows.push(w);
                        Ok(())
                    },
                )?;
                assert_eq!(windows.len(), 1);
                let window = &windows[0];
                assert_eq!(window.sample_rate, 48000);
                assert_eq!(window.coverage, origin..origin + pcm.len() as u64);
                assert!(window.transcript.contains(expected));
                assert!(
                    window
                        .units
                        .as_ref()
                        .unwrap()
                        .iter()
                        .all(|u| u.samples.start >= origin && u.samples.end <= window.coverage.end)
                );
                if let Some(reference) = previous {
                    assert_eq!(windows, reference);
                }
                previous = Some(windows);
            }
        }
        assert!(
            model
                .stream(
                    origin,
                    wav.sample_rate,
                    nxrt_engine::transcription::paired::SpeechOptions {
                        language: Some("unknown"),
                        ..options
                    }
                )
                .is_err()
        );
        use nxrt_engine::application::transport::{Delivery, Limits};
        use nxrt_engine::transcription::paired::{PcmPacket, SpeechStatus};
        let limits = Limits {
            items: 1.try_into()?,
            bytes: (wav.samples.len() * 4).try_into()?,
        };
        let stream = model.stream(origin, wav.sample_rate, options)?;
        let mut run = stream.endpoints(limits, limits);
        run.control.cancel();
        stream.drive(run.worker);
        assert!(
            matches!(run.reader.try_next(),Delivery::Terminal(s) if matches!(s.status,SpeechStatus::Cancelled) && s.published_end.is_none())
        );

        let stream = model.stream(origin, wav.sample_rate, options)?;
        let mut run = stream.endpoints(limits, limits);
        run.sender
            .try_send(PcmPacket {
                offset: origin,
                samples: wav.samples.to_vec().into_boxed_slice(),
            })
            .unwrap();
        run.sender.finish();
        stream.drive(run.worker);
        assert!(
            matches!(run.reader.try_next(),Delivery::Publication(p) if p.transcript==text && Some(p.stop)==c.stop())
        );
        assert!(
            matches!(run.reader.try_next(),Delivery::Terminal(s) if matches!(s.status,SpeechStatus::Completed) && s.published_end==Some(origin+wav.samples.len() as u64))
        );
        assert!(matches!(run.reader.try_next(), Delivery::End));
        for widths in [
            &[16][..],
            &[272],
            &[1600],
            &[7, 131, 10, 1001, 911, 993],
            &[wav.samples.len()],
        ] {
            let mut stream = model.stream(origin, wav.sample_rate, options)?;
            let mut offset = 0;
            for &width in widths.iter().cycle() {
                let end = wav.samples.len().min(offset + width);
                stream.push(
                    origin + offset as u64,
                    &wav.samples[offset..end],
                    || Ok(()),
                    |_| anyhow::bail!("short clip emitted before EOF"),
                )?;
                offset = end;
                if end == wav.samples.len() {
                    break;
                }
            }
            let mut delivered = false;
            stream.finish(
                || Ok(()),
                |caption| {
                    delivered = true;
                    assert_eq!(caption.transcript, text);
                    assert_eq!(Some(caption.stop), c.stop());
                    assert_eq!(caption.coverage, origin..origin + wav.samples.len() as u64);
                    let units = caption.units.unwrap();
                    assert_eq!(units.len(), times.len());
                    for (unit, time) in units.iter().zip(&times) {
                        assert_eq!(unit.text, time.text);
                        assert_eq!(
                            unit.samples,
                            origin + time.samples.start as u64..origin + time.samples.end as u64
                        );
                    }
                    Ok(())
                },
            )?;
            assert!(delivered);
        }
    }
    let expected_languages = model.languages().map(str::to_owned).collect::<Vec<_>>();
    drop(model);
    let inspected = nxrt_engine::application::InspectedModel::inspect(&path, Default::default())?;
    let descriptors: serde_json::Value = serde_json::from_str(&inspected.describe_json()?)?;
    let speech = descriptors
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["contract"] == nxrt_metadata::transcription::paired::ID)
        .unwrap();
    let io = &speech["availability"]["io"];
    assert_eq!(io["languages"], json!(expected_languages));
    assert_eq!(io["delivery"], "windowed");
    if std::env::var_os("NXRT_SPEECH_TRACE").is_some() {
        eprintln!("NXRT_SPEECH_DESCRIPTOR {speech}");
    }
    let mut model = inspected.prepare_speech()?;
    assert_eq!(io["sample_rate"], model.profile().frontend.sampling_rate);
    // Long silence exercises first delivery before EOF and the overlap-only
    // prefix of the final partial window without requiring word alignment.
    let frontend = &model.profile().frontend;
    let rate = frontend.sampling_rate;
    let size = frontend.max_audio_clip_s * rate as usize;
    let overlap = frontend.overlap_chunk_second * rate as usize;
    let tail = rate as usize;
    let silence = vec![0.; size + tail];
    let options = nxrt_engine::transcription::paired::SpeechOptions {
        language: None,
        mode: None,
        timing: false,
        resample: false,
        max_window_samples: size.try_into()?,
    };
    let mut stream = model.stream(0, rate, options)?;
    let mut windows = Vec::new();
    stream.push(
        0,
        &silence,
        || Ok(()),
        |w| {
            windows.push(w);
            Ok(())
        },
    )?;
    assert_eq!(windows.len(), 1);
    assert_eq!(windows[0].coverage, 0..size as u64);
    stream.finish(
        || Ok(()),
        |w| {
            windows.push(w);
            Ok(())
        },
    )?;
    assert_eq!(windows.len(), 2);
    assert_eq!(
        windows[1].context,
        (size - overlap) as u64..silence.len() as u64
    );
    assert_eq!(windows[1].coverage, size as u64..silence.len() as u64);
    for w in windows {
        assert!(w.units.is_none());
        let encoded = model.encode(
            &silence[w.context.start as usize..w.context.end as usize],
            rate,
        )?;
        let cursor = model.transcribe(&encoded, None, None)?;
        assert_eq!(Some(w.stop), cursor.stop());
        assert_eq!(w.transcript, model.text(&cursor)?);
    }
    drop(model);
    use nxrt_engine::application::transport::{Delivery, Limits};
    use nxrt_engine::transcription::paired::{SpeechRequest, SpeechStatus};
    let inspected = nxrt_engine::application::InspectedModel::inspect(&path, Default::default())?;
    let mut runner =
        nxrt_engine::application::StreamRunner::prepare(move || inspected.prepare_speech(), None)?;
    let limits = Limits {
        items: 1.try_into()?,
        bytes: (size * 4).try_into()?,
    };
    let make_request = || SpeechRequest {
        origin: 0,
        sample_rate: rate,
        language: None,
        mode: None,
        timing: false,
        resample: false,
        max_window_samples: options.max_window_samples,
        input: limits,
        output: limits,
    };
    let mut bad = make_request();
    bad.sample_rate = 0;
    assert!(runner.start(bad).is_err());
    let mut run = runner.start(make_request())?;
    assert!(
        runner
            .start(make_request())
            .err()
            .unwrap()
            .to_string()
            .contains("busy")
    );
    run.control.cancel();
    loop {
        let epoch = run.control.epoch();
        match run.output.try_next() {
            Delivery::Pending => run.control.wait(epoch),
            Delivery::Terminal(outcome) => {
                assert!(matches!(outcome.status, SpeechStatus::Cancelled));
                break;
            }
            _ => panic!("cancelled before input"),
        }
    }
    // Keep one real publication leased across cancellation and runner reuse.
    // Capacity one forces the tail to wait even though the FIFO looks empty.
    use nxrt_engine::transcription::paired::PcmPacket;
    let mut run = runner.start(make_request())?;
    run.input
        .try_send(PcmPacket {
            offset: 0,
            samples: silence[..size].to_vec().into_boxed_slice(),
        })
        .unwrap();
    let held = loop {
        let epoch = run.control.epoch();
        match run.output.try_next() {
            Delivery::Pending => run.control.wait(epoch),
            Delivery::Publication(caption) => break caption,
            _ => panic!("missing first window before EOF"),
        }
    };
    assert_eq!(held.coverage, 0..size as u64);
    let mut packet = PcmPacket {
        offset: size as u64,
        samples: silence[size..].to_vec().into_boxed_slice(),
    };
    loop {
        let epoch = run.control.epoch();
        match run.input.try_send(packet) {
            Ok(()) => break,
            Err(nxrt_engine::application::transport::Rejected::WouldBlock(p)) => {
                packet = p;
                run.control.wait(epoch);
            }
            Err(e) => panic!("unexpected tail rejection {e:?}"),
        }
    }
    run.input.finish();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    while run.control.metrics().output.blocked_attempts == 0 {
        assert!(run.control.outcome().is_none(), "tail bypassed the lease");
        assert!(
            std::time::Instant::now() < deadline,
            "tail did not reach the queue"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    run.control.cancel();
    loop {
        let epoch = run.control.epoch();
        match run.output.try_next() {
            Delivery::Pending => run.control.wait(epoch),
            Delivery::Terminal(outcome) => {
                assert!(matches!(outcome.status, SpeechStatus::Cancelled));
                assert_eq!(outcome.published_end, Some(size as u64));
                break;
            }
            _ => panic!("unexpected publication after cancelling blocked tail"),
        }
    }
    let stats = run.control.metrics();
    eprintln!("paired speech held-lease trace {stats:?}");
    assert_eq!(stats.input.accepted, 2);
    assert_eq!(stats.input.peak_items, 1);
    assert_eq!(stats.input.peak_bytes, size * 4);
    assert_eq!(stats.output.accepted, 1);
    assert_eq!(stats.output.peak_items, 1);
    assert!(stats.first_publication.is_some());
    assert!(stats.cancellation_to_outcome.is_some());
    drop(run);
    let mut run = runner.start(make_request())?;
    run.input.finish();
    loop {
        let epoch = run.control.epoch();
        if let Some(outcome) = run.control.outcome() {
            assert!(matches!(outcome.status, SpeechStatus::Completed));
            break;
        }
        run.control.wait(epoch);
    }
    assert_eq!(held.coverage.end, size as u64);
    drop(held);
    let run = runner.start(make_request())?;
    runner.close();
    runner.close();
    assert!(matches!(
        run.control.outcome().unwrap().status,
        SpeechStatus::Cancelled
    ));
    assert!(runner.start(make_request()).is_err());
    Ok(())
}
