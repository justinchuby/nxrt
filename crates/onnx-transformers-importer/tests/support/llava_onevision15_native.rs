use super::*;
use onnx_transformers_importer::{
    import_llava_onevision15_frame_block_checkpoint,
    import_llava_onevision15_frame_prelude_checkpoint, import_llava_onevision15_merger_checkpoint,
    import_llava_onevision15_patch_stem_checkpoint,
};

#[test]
fn llava_onevision15_patch_stem_keeps_original_spatial_kernel_and_row_order() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "llava_onevision1_5",
        "architectures": ["LlavaOnevision1_5ForConditionalGeneration"], "torch_dtype": "bfloat16",
        "vision_config": {"model_type": "rice_vit", "hidden_size": 2, "in_channels": 2,
            "patch_size": 2, "temporal_patch_size": 1}
    });
    let name = "visual.patch_embed.proj.weight";
    let kernel = [
        1., 0., 0., 2., 0., -1., 0., 0., 0., -2., 0.5, 0., 1., 0., 0., 0.25,
    ];
    let tensors = [
        SourceTensor {
            name: name.into(),
            shape: vec![2, 2, 2, 2],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&kernel),
        },
        SourceTensor {
            name: "model.language_model.embed_tokens.weight".into(),
            shape: vec![1, 1],
            dtype: "BF16",
            bytes: vec![0; 2],
        },
    ];
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let admission = Arc::new(Admission::default());
    let imported = import_llava_onevision15_patch_stem_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    assert_eq!(imported.patch_shape, [2, 2, 2]);
    assert_eq!(imported.dtype, DataType::BFloat16);
    let initializer = imported.weights.named_initializer(name).unwrap();
    let weight = initializer.weight();
    let WeightRef::External {
        path, offset, dims, ..
    } = weight
    else {
        panic!("expected external patch kernel")
    };
    assert_eq!((path, *offset), (&windows[name].0, windows[name].1));
    assert_eq!(dims, &[2, 2, 2, 2]);
    assert_eq!(imported.weights.bytes(weight).unwrap(), tensors[0].bytes);

    let values = [
        0.991f32, 2., 3., 4., 5., 6., 7., 8., -3., 0.333, -1., 2., 0.55, 3., -2., 4.,
    ];
    let pixels = Tensor::from_f32(&[2, 8], &values).unwrap();
    let out = session(imported.graph, imported.weights, "none")
        .run(&[("pixel_values", &pixels)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 2]);
    let expected = values
        .chunks_exact(8)
        .flat_map(|row| {
            kernel.chunks_exact(8).map(move |w| {
                row.iter()
                    .zip(w)
                    .map(|(&x, w)| half::bf16::from_f32(x).to_f32() * w)
                    .sum::<f32>()
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&expected));
}

#[test]
fn llava_onevision15_frame_prelude_packs_class_rows_and_learned_angles() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type": "llava_onevision1_5", "torch_dtype": "bfloat16",
        "vision_config": {"model_type": "rice_vit", "hidden_size": 4, "num_heads": 1,
            "in_channels": 3, "patch_size": 2, "layer_norm_eps": 0.25}
    });
    let class = [2., -1., 4., 1.];
    let angles = [0.5_f32, -1.25];
    let scale = [0.5, 2., 1., 0.25];
    let bias = [0., 0.25, -0.125, 1.];
    let mut tensors = Vec::new();
    for (i, (role, shape, data)) in [
        ("class_embedding", vec![4], class.as_slice()),
        ("class_pos_emb", vec![1, 2], angles.as_slice()),
        ("pre_layernorm.weight", vec![4], scale.as_slice()),
        ("pre_layernorm.bias", vec![4], bias.as_slice()),
    ]
    .into_iter()
    .enumerate()
    {
        tensors.push(SourceTensor {
            name: format!("visual.{role}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(data),
        });
        tensors.push(SourceTensor {
            name: format!("visual.unrelated.{i}"),
            shape: vec![1],
            dtype: "BF16",
            bytes: vec![0; 2],
        });
    }
    let windows = write_checkpoint(root.path(), &config, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let admission = Arc::new(Admission::default());
    let (graph, weights) = import_llava_onevision15_frame_prelude_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    for tensor in tensors.iter().step_by(2) {
        let initializer = weights.named_initializer(&tensor.name).unwrap();
        let weight = initializer.weight();
        let WeightRef::External {
            path, offset, dims, ..
        } = weight
        else {
            panic!("expected original prelude tensor {}", tensor.name);
        };
        assert_eq!(
            (path, *offset),
            (&windows[&tensor.name].0, windows[&tensor.name].1)
        );
        assert_eq!(dims, &tensor.shape);
        assert_eq!(weights.bytes(weight).unwrap(), tensor.bytes);
    }
    let rows = [[1., 3., 2., 0.], [0., 2., 2., 0.], [-1., 0., 1., 2.]];
    let hidden = Tensor::from_raw(
        DataType::BFloat16,
        vec![3, 4],
        &voxtral_bf16_bytes(rows.as_flattened()),
    )
    .unwrap();
    let cos_rows = [[1., 1.], [0.75, 0.5], [0.25, 0.125]];
    let sin_rows = [[0., 0.], [0.25, -0.5], [-0.75, 0.5]];
    let cos = Tensor::from_f32(&[3, 2], cos_rows.as_flattened()).unwrap();
    let sin = Tensor::from_f32(&[3, 2], sin_rows.as_flattened()).unwrap();
    let map = [0i64, 1, 2, 0, 3].map(i64::to_le_bytes);
    let map = Tensor::from_raw(DataType::Int64, vec![5], map.as_flattened()).unwrap();
    let out = session(graph, weights, "none")
        .run(&[
            ("patch_hidden_states", &hidden),
            ("patch_rotary_cos", &cos),
            ("patch_rotary_sin", &sin),
            ("frame_pack", &map),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [5, 4]);
    let want = [class, rows[0], rows[1], class, rows[2]].map(|x| {
        let mean = x.iter().sum::<f32>() / 4.;
        let var = x.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / 4.;
        std::array::from_fn::<_, 4, _>(|j| (x[j] - mean) / (var + 0.25).sqrt() * scale[j] + bias[j])
    });
    assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(want.as_flattened()));
    for (i, (class, rows)) in [
        (angles.map(f32::cos), cos_rows),
        (angles.map(f32::sin), sin_rows),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(out[i + 1].shape, [5, 2]);
        let expected = [class, rows[0], rows[1], class, rows[2]];
        for (got, want) in out[i + 1].to_vec_f32().iter().zip(expected.as_flattened()) {
            assert!((got - want).abs() < 1e-7);
        }
    }
}

#[test]
fn llava_onevision15_merger_normalizes_before_grouping_and_retains_original_weights() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "llava_onevision1_5",
        "architectures": ["LlavaOnevision1_5ForConditionalGeneration"], "torch_dtype": "bfloat16",
        "vision_config": {"model_type": "rice_vit", "hidden_size": 2, "in_channels": 3,
            "patch_size": 2, "spatial_merge_size": 2, "out_hidden_size": 2, "layer_norm_eps": 0.25}
    });
    let mut incomplete = cfg.clone();
    incomplete["vision_config"]["out_hidden_size"] = Value::Null;
    write_config(root.path(), &incomplete);
    let admission = Arc::new(Admission::default());
    let Err(err) = import_llava_onevision15_merger_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    ) else {
        panic!("merger must require the original output width");
    };
    assert!(err.to_string().contains("vision_config.out_hidden_size"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 0);
    let mut first = vec![0.; 64];
    for row in 0..8 {
        first[row * 8 + (row + 3) % 8] = 1.;
    }
    let mut tensors = Vec::new();
    for (i, (role, shape, data)) in [
        ("ln_q.weight", vec![2], vec![2., 0.5]),
        ("ln_q.bias", vec![2], vec![0.25, -0.125]),
        ("mlp.0.weight", vec![8, 8], first),
        (
            "mlp.0.bias",
            vec![8],
            (0..8).map(|j| j as f32 / 8. - 0.5).collect(),
        ),
        (
            "mlp.2.weight",
            vec![2, 8],
            vec![
                1., 2., 0., 0., -1., 0., 0., 0., 0., 0., 1., -1., 0., 0., 1., 0.,
            ],
        ),
        ("mlp.2.bias", vec![2], vec![0.125, -0.25]),
    ]
    .into_iter()
    .enumerate()
    {
        tensors.push(SourceTensor {
            name: format!("visual.merger.{role}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&data),
        });
        tensors.push(SourceTensor {
            name: format!("unrelated.{i}"),
            shape: vec![1],
            dtype: "BF16",
            bytes: vec![0; 2],
        });
    }
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let (graph, weights) = import_llava_onevision15_merger_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    for tensor in tensors.iter().step_by(2) {
        let initializer = weights.named_initializer(&tensor.name).unwrap();
        let weight = initializer.weight();
        let WeightRef::External {
            path, offset, dims, ..
        } = weight
        else {
            panic!("expected external merger parameter {}", tensor.name);
        };
        assert_eq!(
            (path, *offset),
            (&windows[&tensor.name].0, windows[&tensor.name].1)
        );
        assert_eq!(dims, &tensor.shape);
        assert_eq!(weights.bytes(weight).unwrap(), tensor.bytes);
    }
    let states = Tensor::from_raw(
        DataType::BFloat16,
        vec![2, 4, 2],
        &voxtral_bf16_bytes(&[
            3., 1., -2., 2., 2., 2., 1., 2., 4., 2., 3., 1., 0., 1., 1., -1.,
        ]),
    )
    .unwrap();
    let out = session(graph, weights, "none")
        .run(&[("patch_hidden_states", &states)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 2]);
    // Scalar LayerNorm, rotated affine rows, erf GELU and output affine, rounded at each BF16 boundary.
    assert_eq!(
        out[0].as_bytes(),
        voxtral_bf16_bytes(&[-0.185_546_88, -0.375, -0.055_664_063, -2.234_375])
    );
}

#[test]
fn llava_onevision15_frame_block_matches_rotated_segment_attention_and_gelu() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type": "llava_onevision1_5", "torch_dtype": "bfloat16",
        "vision_config": {"model_type": "rice_vit", "hidden_size": 4, "num_heads": 1, "depth": 2,
            "intermediate_size": 1, "in_channels": 3, "patch_size": 2, "layer_norm_eps": 0.25}
    });
    let diag = |scale| {
        (0..16)
            .map(|j| if j % 5 == 0 { scale } else { 0. })
            .collect::<Vec<_>>()
    };
    let mut tensors = Vec::new();
    for (role, shape, data) in [
        ("norm1.weight", vec![4], vec![1.; 4]),
        ("norm1.bias", vec![4], vec![0.; 4]),
        (
            "attn.qkv.weight",
            vec![12, 4],
            [diag(1.), diag(-0.5), diag(2.)].concat(),
        ),
        ("attn.qkv.bias", vec![12], vec![0.; 12]),
        ("attn.proj.weight", vec![4, 4], diag(1.)),
        ("attn.proj.bias", vec![4], vec![0.; 4]),
        ("norm2.weight", vec![4], vec![1.; 4]),
        ("norm2.bias", vec![4], vec![0.; 4]),
        ("mlp.fc1.weight", vec![1, 4], vec![0.5, 0., 0., 0.]),
        ("mlp.fc1.bias", vec![1], vec![0.25]),
        ("mlp.fc2.weight", vec![4, 1], vec![0.5, -1., 0., 0.25]),
        ("mlp.fc2.bias", vec![4], vec![0., 0.125, 0., 0.]),
    ] {
        tensors.push(SourceTensor {
            name: format!("visual.blocks.1.{role}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&data),
        });
        tensors.push(SourceTensor {
            name: format!("visual.blocks.0.{role}"),
            shape: vec![1],
            dtype: "BF16",
            bytes: vec![0; 2],
        });
    }
    let windows = write_checkpoint(root.path(), &config, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let admission = Arc::new(Admission::default());
    let (graph, weights) = import_llava_onevision15_frame_block_checkpoint(
        root.path(),
        1,
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    let packed = "visual.blocks.1.attn.qkv.weight";
    let initializer = weights.named_initializer(packed).unwrap();
    let weight = initializer.weight();
    let WeightRef::External {
        path, offset, dims, ..
    } = weight
    else {
        panic!("expected original fused QKV parameter");
    };
    assert_eq!((path, *offset), (&windows[packed].0, windows[packed].1));
    assert_eq!(dims, &[12, 4]);
    assert_eq!(weights.bytes(weight).unwrap(), tensors[4].bytes);

    let rows = [[3., 1., 0., -1.], [0., 2., 3., 1.], [-2., 1., 0., 4.]];
    let cos_rows = [[1., 0.], [0., 1.], [1., 1.]];
    let sin_rows = [[0., 1.], [1., 0.], [0., 0.]];
    let frames = [10i64, 10, 22];
    let hidden = Tensor::from_raw(
        DataType::BFloat16,
        vec![3, 4],
        &voxtral_bf16_bytes(rows.as_flattened()),
    )
    .unwrap();
    let cos = Tensor::from_f32(&[3, 2], cos_rows.as_flattened()).unwrap();
    let sin = Tensor::from_f32(&[3, 2], sin_rows.as_flattened()).unwrap();
    let id_bytes = frames.map(i64::to_le_bytes);
    let ids = Tensor::from_raw(DataType::Int64, vec![3], id_bytes.as_flattened()).unwrap();
    let out = session(graph, weights, "none")
        .run(&[
            ("hidden_states", &hidden),
            ("rotary_cos", &cos),
            ("rotary_sin", &sin),
            ("frame_ids", &ids),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [3, 4]);
    let bf = |x| half::bf16::from_f32(x).to_f32();
    let norm = |x: [f32; 4]| {
        let mean = x.iter().sum::<f32>() / 4.;
        let centered = x.map(|a| a - mean);
        let var = centered.iter().map(|a| a * a).sum::<f32>() / 4.;
        centered.map(|a| bf(a / (var + 0.25).sqrt()))
    };
    let z = rows.map(norm);
    let rotate = |i: usize, gain| {
        let [a, b, c, d] = z[i].map(|x| bf(x * gain));
        let [u, v] = cos_rows[i];
        let [s, t] = sin_rows[i];
        [a * u - c * s, b * v - d * t, c * u + a * s, d * v + b * t].map(bf)
    };
    let expected: [[f32; 4]; 3] = std::array::from_fn(|i| {
        let q = rotate(i, 1.);
        let scores = (0..3)
            .filter(|&j| frames[j] == frames[i])
            .map(|j| {
                let dot = q
                    .into_iter()
                    .zip(rotate(j, -0.5))
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
                (j, bf(bf(dot) * 0.5))
            })
            .collect::<Vec<_>>();
        let max = scores
            .iter()
            .map(|&(_, s)| s)
            .fold(f32::NEG_INFINITY, f32::max);
        let sum = scores.iter().map(|&(_, s)| (s - max).exp()).sum::<f32>();
        let y = std::array::from_fn(|lane| {
            let a = scores
                .iter()
                .map(|&(j, s)| bf((s - max).exp() / sum) * bf(2. * z[j][lane]))
                .sum::<f32>();
            bf(rows[i][lane] + bf(a))
        });
        let a = f64::from(bf(norm(y)[0] * 0.5 + 0.25));
        let u = a / std::f64::consts::SQRT_2;
        let mut term = u;
        let mut integral = term;
        for n in 1..16 {
            term *= -u * u / f64::from(n);
            integral += term / f64::from(2 * n + 1);
        }
        let gelu = bf((a * (0.5 + integral / std::f64::consts::PI.sqrt())) as f32);
        let residual = [gelu * 0.5, 0.125 - gelu, 0., gelu * 0.25];
        std::array::from_fn(|lane| bf(y[lane] + bf(residual[lane])))
    });
    assert_eq!(
        out[0].as_bytes(),
        voxtral_bf16_bytes(expected.as_flattened())
    );
}
