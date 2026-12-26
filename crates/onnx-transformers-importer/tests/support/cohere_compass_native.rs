use super::*;
use onnx_transformers_importer::import_cohere_compass_frame_block_checkpoint;
use onnx_transformers_importer::{
    CohereCompassMerger, import_cohere_compass_merger_checkpoint,
    import_cohere_compass_patch_stem_checkpoint, import_cohere_compass_positions_checkpoint,
};

#[test]
fn compass_frame_block_keeps_packed_qkv_and_matches_eager_bf16() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type": "cohere_compass", "architectures": ["CohereCompassForConditionalGeneration"],
        "vision_config": {"model_type": "cohere_compass_vision", "hidden_size": 4, "num_heads": 1,
            "depth": 2, "intermediate_size": 1,"in_channels": 3, "patch_size": 2,
            "temporal_patch_size": 2, "dtype": "bfloat16", "hidden_act": "gelu_pytorch_tanh"}
    });
    let diag = |gain| {
        (0..16)
            .map(|i| if i % 5 == 0 { gain } else { 0. })
            .collect::<Vec<_>>()
    };
    let prefix = "model.visual.blocks";
    let mut tensors = Vec::new();
    for (role, shape, values) in [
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
        ("mlp.linear_fc1.weight", vec![1, 4], vec![0.5, 0., 0., 0.]),
        ("mlp.linear_fc1.bias", vec![1], vec![0.25]),
        (
            "mlp.linear_fc2.weight",
            vec![4, 1],
            vec![0.5, -1., 0., 0.25],
        ),
        ("mlp.linear_fc2.bias", vec![4], vec![0., 0.125, 0., 0.]),
    ] {
        tensors.push(SourceTensor {
            name: format!("{prefix}.1.{role}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&values),
        });
        tensors.push(SourceTensor {
            name: format!("{prefix}.0.{role}"),
            shape: vec![1],
            dtype: "BF16",
            bytes: vec![0; 2],
        });
    }
    let windows = write_checkpoint(root.path(), &config, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let admission = Arc::new(Admission::default());
    let (graph, weights) = import_cohere_compass_frame_block_checkpoint(
        root.path(),
        1,
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    let qkv = &tensors[4];
    let initializer = weights.named_initializer(&qkv.name).unwrap();
    let weight = initializer.weight();
    let WeightRef::External {
        path, offset, dims, ..
    } = weight
    else {
        panic!("expected external fused QKV");
    };
    assert_eq!(
        (path, *offset),
        (&windows[&qkv.name].0, windows[&qkv.name].1)
    );
    assert_eq!(dims, &[12, 4]);
    assert_eq!(weights.bytes(weight).unwrap(), qkv.bytes);
    let states = Tensor::from_raw(
        DataType::BFloat16,
        vec![3, 4],
        &voxtral_bf16_bytes(&[3., 1., 0., -1., 0., 2., 3., 1., -2., 1., 0., 4.]),
    )
    .unwrap();
    let cos = Tensor::from_f32(&[3, 2], &[1., 0., 0., 1., 1., 1.]).unwrap();
    let sin = Tensor::from_f32(&[3, 2], &[0., 1., 1., 0., 0., 0.]).unwrap();
    let ids = Tensor::from_i64(&[3], &[10, 10, 22]).unwrap();
    let out = session(graph, weights, "none")
        .run(&[
            ("hidden_states", &states),
            ("rotary_cos", &cos),
            ("rotary_sin", &sin),
            ("frame_ids", &ids),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [3, 4]);
    // Scalar segmented eager attention and tanh GELU with source BF16 rounding points.
    let expected = [
        1.78125,
        1.546875,
        1.8515625,
        -2.125,
        1.8515625,
        2.390625,
        2.828125,
        -0.980_468_75,
        -4.625,
        1.4921875,
        -0.691_406_25,
        6.96875,
    ];
    assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&expected));
}

#[test]
fn compass_positions_follow_aligned_corners_and_packed_merge_order() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "cohere_compass_vision", "hidden_size": 1, "in_channels": 3,
        "patch_size": 2, "temporal_patch_size": 2, "dtype": "bfloat16",
        "spatial_merge_size": 2, "num_position_embeddings": 9
    });
    let table = [0., 1., 4., 2., 3., 5., 8., 10., 18.];
    let tensors = [
        SourceTensor {
            name: "pos_embed.weight".into(),
            shape: vec![9, 1],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&table),
        },
        SourceTensor {
            name: "unrelated.weight".into(),
            shape: vec![1],
            dtype: "BF16",
            bytes: vec![0; 2],
        },
    ];
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let admission = Arc::new(Admission::default());
    let model = import_cohere_compass_positions_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    let key = "pos_embed.weight";
    let initializer = model.weights.named_initializer(key).unwrap();
    let weight = initializer.weight();
    let WeightRef::External {
        path, offset, dims, ..
    } = weight
    else {
        panic!("expected external position table");
    };
    assert_eq!((path, *offset), (&windows[key].0, windows[key].1));
    assert_eq!(dims, &[9, 1]);
    assert_eq!(model.weights.bytes(weight).unwrap(), tensors[0].bytes);

    let grids = [[2, 2, 4], [1, 2, 2]];
    let error = model.prepare_inputs([20, 1], &grids, 79).err().unwrap();
    assert!(error.to_string().contains("79-element budget"));
    let plan = model.prepare_inputs([20, 1], &grids, 80).unwrap();
    assert_eq!(plan.interp_indices[0], [0, 1, 3, 4]);
    assert_eq!(plan.interp_indices[3], [6, 7, 6, 7]);
    assert_eq!(plan.interp_weights[0], [1., 0., 0., 0.]);
    let ids = Tensor::from_i64(&[20, 4], plan.interp_indices.as_flattened()).unwrap();
    let weights = Tensor::from_f32(&[20, 4], plan.interp_weights.as_flattened()).unwrap();
    let states = [-0.5; 20];
    let x = Tensor::from_raw(
        DataType::BFloat16,
        vec![20, 1],
        &voxtral_bf16_bytes(&states),
    )
    .unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[
            ("patch_hidden_states", &x),
            ("interp_indices", &ids),
            ("interp_weights", &weights),
        ])
        .unwrap();
    let row = [0., 2. / 3., 8., 28. / 3., 2., 4., 38. / 3., 18.];
    let want = row
        .repeat(2)
        .into_iter()
        .chain([0., 4., 8., 18.])
        .map(|pos| half::bf16::from_f32(pos).to_f32() - 0.5)
        .collect::<Vec<_>>();
    assert_eq!(out[0].shape, [20, 1]);
    assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&want));
}

#[test]
fn compass_mergers_normalize_the_final_patches_and_deepstack_groups_differently() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "cohere_compass", "architectures": ["CohereCompassForConditionalGeneration"],
        "vision_config": {"model_type": "cohere_compass_vision", "hidden_size": 1,
            "in_channels": 3, "patch_size": 2, "temporal_patch_size": 2, "dtype": "bfloat16",
            "spatial_merge_size": 2, "out_hidden_size": 1, "deepstack_visual_indexes": [2]}
    });
    let identity = (0..16)
        .map(|i| if i % 5 == 0 { 1. } else { 0. })
        .collect::<Vec<_>>();
    let mut tensors = Vec::new();
    for (prefix, n) in [("merger.", 1), ("deepstack_merger_list.0.", 4)] {
        for (role, shape, data) in [
            ("norm.weight", vec![n], vec![1.; n]),
            ("norm.bias", vec![n], vec![0.; n]),
            ("linear_fc1.weight", vec![4, 4], identity.clone()),
            ("linear_fc1.bias", vec![4], vec![0.; 4]),
            ("linear_fc2.weight", vec![1, 4], vec![0., 0., 0., 1.]),
            ("linear_fc2.bias", vec![1], vec![0.125]),
        ] {
            tensors.push(SourceTensor {
                name: format!("model.visual.{prefix}{role}"),
                shape,
                dtype: "BF16",
                bytes: voxtral_bf16_bytes(&data),
            });
            tensors.push(SourceTensor {
                name: format!("unrelated.{prefix}{role}"),
                shape: vec![1],
                dtype: "BF16",
                bytes: vec![0; 2],
            });
        }
    }
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let rows = [[-3., -1., 1., 3.], [3., 1., -1., -3.]];
    let input = Tensor::from_raw(
        DataType::BFloat16,
        vec![2, 4, 1],
        &voxtral_bf16_bytes(rows.as_flattened()),
    )
    .unwrap();
    let admission = Arc::new(Admission::default());
    let Err(err) = import_cohere_compass_merger_checkpoint(
        root.path(),
        CohereCompassMerger::DeepStack(1),
        admission.clone(),
        ImportOptions::default(),
    ) else {
        panic!("unconfigured DeepStack slot must be rejected");
    };
    assert!(err.to_string().contains("slot 1 has no configured tap"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 0);
    let bf = |x| half::bf16::from_f32(x).to_f32();
    for (selection, start) in [
        (CohereCompassMerger::Final, 0),
        (CohereCompassMerger::DeepStack(0), 12),
    ] {
        let (graph, weights) = import_cohere_compass_merger_checkpoint(
            root.path(),
            selection,
            admission.clone(),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        for tensor in tensors[start..start + 12].iter().step_by(2) {
            let initializer = weights.named_initializer(&tensor.name).unwrap();
            let w = initializer.weight();
            let WeightRef::External {
                path, offset, dims, ..
            } = w
            else {
                panic!("expected external original merger tensor");
            };
            assert_eq!(
                (path, *offset),
                (&windows[&tensor.name].0, windows[&tensor.name].1)
            );
            assert_eq!(dims, &tensor.shape);
            assert_eq!(weights.bytes(w).unwrap(), tensor.bytes);
        }
        let out = session(graph, weights, "none")
            .run(&[("patch_hidden_states", &input)])
            .unwrap();
        assert_eq!(out[0].shape, [2, 1]);
        let expected = if start == 0 {
            [0.125; 2]
        } else {
            rows.map(|r| {
                let x = f64::from(bf(r[3] / (5.000_001_f32).sqrt()));
                let u = x / std::f64::consts::SQRT_2;
                let (mut term, mut area) = (u, u);
                for i in 1..16 {
                    term *= -u * u / f64::from(i);
                    area += term / f64::from(2 * i + 1);
                }
                bf((x * (0.5 + area / std::f64::consts::PI.sqrt())) as f32) + 0.125
            })
        };
        assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&expected));
    }
    assert_eq!(admission.calls.load(Ordering::SeqCst), 2);
}

#[test]
fn compass_stem_preserves_original_temporal_kernel_and_affine_output() {
    for parent in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let vision = json!({
            "model_type": "cohere_compass_vision", "hidden_size": 2, "in_channels": 1,
            "patch_size": 2, "temporal_patch_size": 3, "dtype": "bfloat16"
        });
        let (cfg, prefix) = if parent {
            (
                json!({"model_type":"cohere_compass","architectures":["CohereCompassForConditionalGeneration"],
                "vision_config":vision}),
                "model.visual.patch_embed.proj.",
            )
        } else {
            (vision, "patch_embed.proj.")
        };
        let kernel = [
            [1., 0., 0.5, 0., 0., -1., 0., 0., 1., 0., 0., 2.],
            [0., 1., 0., -1., 0.25, 0., 0., 0., 0., 0.5, 0., 0.],
        ];
        let bias = [0.125, -0.5];
        let tensors = [
            SourceTensor {
                name: format!("{prefix}weight"),
                shape: vec![2, 1, 3, 2, 2],
                dtype: "BF16",
                bytes: voxtral_bf16_bytes(kernel.as_flattened()),
            },
            SourceTensor {
                name: "model.language_model.embed_tokens.weight".into(),
                shape: vec![1],
                dtype: "BF16",
                bytes: vec![0; 2],
            },
            SourceTensor {
                name: format!("{prefix}bias"),
                shape: vec![2],
                dtype: "BF16",
                bytes: voxtral_bf16_bytes(&bias),
            },
        ];
        let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
        fs::remove_file(root.path().join(SHARD_B)).unwrap();
        let admission = Arc::new(Admission::default());
        let stem = import_cohere_compass_patch_stem_checkpoint(
            root.path(),
            admission.clone(),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
        assert_eq!(stem.patch_shape, [1, 3, 2, 2]);
        assert_eq!(stem.dtype, DataType::BFloat16);
        for tensor in tensors.iter().step_by(2) {
            let init = stem.weights.named_initializer(&tensor.name).unwrap();
            let weight = init.weight();
            let WeightRef::External {
                path, offset, dims, ..
            } = weight
            else {
                panic!("expected external Compass weight");
            };
            assert_eq!(
                (path, *offset),
                (&windows[&tensor.name].0, windows[&tensor.name].1)
            );
            assert_eq!(dims, &tensor.shape);
            assert_eq!(stem.weights.bytes(weight).unwrap(), tensor.bytes);
        }
        let pixels = (0..24).map(|i| (i as f32 - 10.) / 13.).collect::<Vec<_>>();
        let x = Tensor::from_f32(&[2, 12], &pixels).unwrap();
        let out = session(stem.graph, stem.weights, "none")
            .run(&[("pixel_values", &x)])
            .unwrap();
        let want = pixels
            .chunks_exact(12)
            .flat_map(|row| {
                kernel.iter().zip(bias).map(move |(k, b)| {
                    row.iter()
                        .zip(k)
                        .map(|(&x, &w)| half::bf16::from_f32(x).to_f32() * w)
                        .sum::<f32>()
                        + b
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(out[0].shape, [2, 2]);
        assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&want));
    }
}
