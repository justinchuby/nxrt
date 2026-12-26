use super::*;
use onnx_transformers_importer::import_cohere_asr_v2_subsampler_checkpoint;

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
