use super::*;
use onnx_transformers_importer::import_parakeet_subsampler_checkpoint;

#[test]
fn parakeet_tdt_relative_attention_uses_signed_query_key_offsets() {
    use onnx_transformers_importer::import_parakeet_attention_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "parakeet_tdt", "architectures": ["ParakeetForTDT"], "dtype": "float32",
        "encoder_config": {"model_type": "parakeet_encoder", "hidden_size": 2,
            "num_mel_bins": 2, "subsampling_factor": 2, "subsampling_conv_channels": 1,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_attention_heads": 1, "num_hidden_layers": 1, "attention_bias": false}
    });
    let identity = vec![1f32, 0., 0., 1.];
    let tensors: Vec<_> = [
        ("q_proj.weight", vec![2, 2], identity.clone()),
        ("k_proj.weight", vec![2, 2], identity.clone()),
        ("v_proj.weight", vec![2, 2], identity.clone()),
        ("o_proj.weight", vec![2, 2], identity.clone()),
        ("relative_k_proj.weight", vec![2, 2], identity),
        ("bias_u", vec![1, 2], vec![0.25, -0.5]),
        ("bias_v", vec![1, 2], vec![0.75, 0.25]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("encoder.layers.0.self_attn.{key}"),
        shape,
        dtype: "F32",
        bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
    })
    .collect();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (graph, weights) = import_parakeet_attention_checkpoint(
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
    let rows = [[1f32, 0.], [0., 2.], [-1., 1.]];
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 3], &[1, 0, 1]).unwrap();
    let run = |native: &mut InferenceSession, rows: &[[f32; 2]; 3]| {
        let x = Tensor::from_f32(&[1, 3, 2], rows.as_flattened()).unwrap();
        native
            .run(&[("hidden_states", &x), ("attention_mask", &mask)])
            .unwrap()
    };
    let out = run(&mut native, &rows);
    let expected = rows
        .iter()
        .enumerate()
        .flat_map(|(i, q)| {
            let scores = [0, 2].map(|j| {
                let k = rows[j];
                let (sin, cos) = (i as f32 - j as f32).sin_cos();
                let ac = (q[0] + 0.25) * k[0] + (q[1] - 0.5) * k[1];
                let bd = (q[0] + 0.75) * sin + (q[1] + 0.25) * cos;
                ((ac + bd) * 2f32.sqrt().recip()).exp()
            });
            let p = scores[1] / (scores[0] + scores[1]);
            [1. - 2. * p, p]
        })
        .collect::<Vec<_>>();
    assert_eq!(out[0].shape, [1, 3, 2]);
    near(&out[0].to_vec_f32(), &expected, "Parakeet relative scores");
    let mut different = rows;
    different[1] = [99., -45.];
    let changed = run(&mut native, &different);
    let a = out[0].to_vec_f32();
    let b = changed[0].to_vec_f32();
    assert_eq!((&a[..2], &a[4..]), (&b[..2], &b[4..]));
}

#[test]
fn parakeet_tdt_subsampler_masks_after_not_before_first_convolution() {
    use onnx_transformers_importer::import_parakeet_encoder_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "parakeet_tdt", "architectures": ["ParakeetForTDT"], "dtype": "float32",
        "encoder_config": {"model_type": "parakeet_encoder", "hidden_size": 2,
            "num_mel_bins": 2, "subsampling_factor": 2, "subsampling_conv_channels": 1,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
            "num_attention_heads": 1, "num_hidden_layers": 1, "attention_bias": false,
            "intermediate_size": 2, "conv_kernel_size": 3, "convolution_bias": false,
            "scale_input": true}
    });
    let mut tensors: Vec<_> = [
        (
            "layers.0.weight",
            vec![1, 1, 3, 3],
            vec![0f32, 0., 0., 0., 1., 0., 0., 2., 0.],
        ),
        ("layers.0.bias", vec![1], vec![1.]),
        ("linear.weight", vec![2, 1], vec![1., -2.]),
        ("linear.bias", vec![2], vec![0.25, -0.5]),
    ]
    .into_iter()
    .map(|(key, shape, data)| SourceTensor {
        name: format!("encoder.subsampling.{key}"),
        shape,
        dtype: "F32",
        bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
    })
    .collect();
    let stem_roles = tensors.len();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("encoder.layers.0.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
    };
    for norm in [
        "norm_feed_forward1",
        "norm_self_att",
        "norm_conv",
        "norm_feed_forward2",
        "norm_out",
    ] {
        add(&format!("{norm}.weight"), &[2], &[0.75, 1.5]);
        add(&format!("{norm}.bias"), &[2], &[0.125, -0.5]);
    }
    for proj in ["q_proj", "k_proj", "v_proj", "o_proj", "relative_k_proj"] {
        add(&format!("self_attn.{proj}.weight"), &[2, 2], &[0.; 4]);
    }
    for name in ["bias_u", "bias_v"] {
        add(&format!("self_attn.{name}"), &[1, 2], &[0.; 2]);
    }
    for i in [1, 2] {
        add(
            &format!("feed_forward{i}.linear1.weight"),
            &[2, 2],
            &[1., 0., 0., 1.],
        );
        add(
            &format!("feed_forward{i}.linear2.weight"),
            &[2, 2],
            &[0., 2., 1., 0.],
        );
    }
    add(
        "conv.pointwise_conv1.weight",
        &[4, 2, 1],
        &[1., 0., 0., 1., 0., 0., 0., 0.],
    );
    add(
        "conv.depthwise_conv.weight",
        &[2, 1, 3],
        &[0., 1., 2., 0., 1., 2.],
    );
    add("conv.pointwise_conv2.weight", &[2, 2, 1], &[1., 0., 0., 1.]);
    for role in ["weight", "bias", "running_mean", "running_var"] {
        add(
            &format!("conv.norm.{role}"),
            &[2],
            &[if matches!(role, "weight" | "running_var") {
                1.
            } else {
                0.
            }; 2],
        );
    }
    let counter = "encoder.layers.0.conv.norm.num_batches_tracked";
    tensors.push(SourceTensor {
        name: counter.into(),
        shape: vec![],
        dtype: "I64",
        bytes: 7i64.to_le_bytes().to_vec(),
    });
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (graph, weights) = import_parakeet_subsampler_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for t in &tensors[..stem_roles] {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let mut native = session(graph, weights, "none");
    let mel = Tensor::from_f32(&[1, 4, 2], &[1., 2., 4., 8., 73., 91., 99., 37.]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 4], &[1, 0, 0, 0]).unwrap();
    let y = native
        .run(&[("input_features", &mel), ("attention_mask", &mask)])
        .unwrap();
    assert_eq!(y[0].shape, [1, 2, 2]);
    assert_eq!(y[0].to_vec_f32(), [10.25, -20.5, 0.25, -0.5]);
    assert_eq!(y[1].as_bytes(), [1, 0]);

    let (graph, weights) = import_parakeet_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(weights.named_initializer(counter).is_none());
    for t in &tensors[..tensors.len() - 1] {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let out = session(graph, weights, "none")
        .run(&[("input_features", &mel), ("attention_mask", &mask)])
        .unwrap();
    let norm = |[a, b]: [f32; 2]| {
        let mean = (a + b) * 0.5;
        let [a, b] = [a - mean, b - mean];
        let inv = ((a * a + b * b) * 0.5 + 1e-5).sqrt().recip();
        [a * inv * 0.75 + 0.125, b * inv * 1.5 - 0.5]
    };
    let silu = |x: f32| x / (1. + (-x).exp());
    let ffn = |x: [f32; 2]| {
        let [a, b] = norm(x);
        [x[0] + silu(b), x[1] + 0.5 * silu(a)]
    };
    let x = ffn([10.25 * 2f32.sqrt(), -20.5 * 2f32.sqrt()]);
    let [a, b] = norm(x).map(|v| silu(v * 0.5 / (1f32 + 1e-5).sqrt()));
    let expected = norm(ffn([x[0] + a, x[1] + b]));
    assert_eq!(out[0].shape, [1, 2, 2]);
    near(
        &out[0].to_vec_f32()[..2],
        &expected,
        "Parakeet encoded valid frame",
    );
    assert_eq!(out[1].dtype, DataType::Int32);
    assert_eq!(out[1].as_bytes(), [1, 0, 0, 0, 0, 0, 0, 0]);
}
