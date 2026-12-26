use super::*;
use onnx_transformers_importer::{
    import_vitpose_backbone_checkpoint, import_vitpose_heatmaps_checkpoint,
    import_vitpose_patch_stem_checkpoint,
};

#[test]
fn vitpose_plus_selects_a_separate_biased_expert_for_each_image() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"vitpose_backbone","image_size":[5,10],"patch_size":5,
        "num_channels":1,"hidden_size":3,"num_attention_heads":1,"num_hidden_layers":1,
        "mlp_ratio":1,"num_experts":2,"part_features":1,"hidden_act":"relu",
        "qkv_bias":false,"layer_norm_eps":0.25
    });
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: key.into(),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    add(
        "embeddings.patch_embeddings.projection.weight",
        &[3, 1, 5, 5],
        &[0.; 75],
    );
    add(
        "embeddings.patch_embeddings.projection.bias",
        &[3],
        &[0.; 3],
    );
    add(
        "embeddings.position_embeddings",
        &[1, 3, 3],
        &[0., 0., 0., 1., 0., -1., 0., 2., 1.],
    );
    for norm in [
        "layernorm",
        "encoder.layer.0.layernorm_before",
        "encoder.layer.0.layernorm_after",
    ] {
        add(&format!("{norm}.weight"), &[3], &[1.; 3]);
        add(&format!("{norm}.bias"), &[3], &[0.; 3]);
    }
    for name in ["query", "key", "value"] {
        add(
            &format!("encoder.layer.0.attention.attention.{name}.weight"),
            &[3, 3],
            &[0.; 9],
        );
    }
    for (role, width, weight, bias) in [
        ("attention.output.dense", 3, &[0.; 9][..], &[0.; 3][..]),
        ("mlp.fc1", 3, &[0.; 9][..], &[1., 2., -1.][..]),
        (
            "mlp.fc2",
            2,
            &[1., 0., 0., 0., 1., 0.][..],
            &[0.5, -0.25][..],
        ),
        ("mlp.experts.0", 1, &[2., 0., 0.][..], &[0.5][..]),
        ("mlp.experts.1", 1, &[0., -1., 0.][..], &[-0.5][..]),
    ] {
        add(
            &format!("encoder.layer.0.{role}.weight"),
            &[width, 3],
            weight,
        );
        add(&format!("encoder.layer.0.{role}.bias"), &[width], bias);
    }
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    let model = import_vitpose_backbone_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.dataset_experts, Some(2));
    for key in [
        "encoder.layer.0.mlp.experts.0.weight",
        "encoder.layer.0.mlp.experts.1.bias",
    ] {
        let initializer = model.weights.named_initializer(key).unwrap();
        let WeightRef::External { path, offset, .. } = initializer.weight() else {
            panic!("expected original expert storage");
        };
        assert_eq!((path, *offset), (&windows[key].0, windows[key].1));
    }
    let x = Tensor::from_f32(&[3, 1, 5, 10], &[0.; 150]).unwrap();
    let index = Tensor::from_i64(&[3], &[1, 0, -1]).unwrap();
    let mut native = session(model.graph, model.weights, "none");
    let out = native
        .run(&[("pixel_values", &x), ("dataset_index", &index)])
        .unwrap();
    assert_eq!(out[0].shape, [3, 2, 3]);
    let wanted = [-2.5, 2.5, 0.]
        .into_iter()
        .flat_map(|tail| {
            [[2.5, 1.75, tail - 1.], [1.5, 3.75, tail + 1.]]
                .into_iter()
                .flat_map(|v| {
                    let mean = v.iter().sum::<f32>() / 3.;
                    let z = v.map(|x| x - mean);
                    let denom = (z.iter().map(|x| x * x).sum::<f32>() / 3. + 0.25).sqrt();
                    z.map(|x| x / denom)
                })
        })
        .collect::<Vec<_>>();
    near(
        &out[0].to_vec_f32(),
        &wanted,
        "per-image original ViTPose+ expert tails",
    );
    let short = Tensor::from_i64(&[1], &[0]).unwrap();
    assert!(
        native
            .run(&[("pixel_values", &x), ("dataset_index", &short)])
            .is_err()
    );
}

#[test]
fn vitpose_classic_heatmaps_preserve_deconv_channels_and_batchnorm_statistics() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"vitpose","use_simple_decoder":false,
        "id2label":{"0":"Joint"},"label2id":{"Joint":0},
        "backbone_config":{"image_size":[5,10],"patch_size":5,"num_channels":1,
            "hidden_size":2,"num_attention_heads":1,"out_indices":[0],"layer_norm_eps":0.25}
    });
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: key.into(),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    add(
        "backbone.embeddings.patch_embeddings.projection.weight",
        &[2, 1, 5, 5],
        &[0.; 50],
    );
    add(
        "backbone.embeddings.patch_embeddings.projection.bias",
        &[2],
        &[0.; 2],
    );
    add(
        "backbone.embeddings.position_embeddings",
        &[1, 3, 2],
        &[0., 0., 1., -1., -2., 2.],
    );
    add("backbone.layernorm.weight", &[2], &[1.; 2]);
    add("backbone.layernorm.bias", &[2], &[0.; 2]);
    let mut first = vec![0.; 2 * 256 * 16];
    first[(256 + 3) * 16 + 5] = 2.;
    first[(256 + 3) * 16 + 6] = -1.;
    add("head.deconv1.weight", &[2, 256, 4, 4], &first);
    let mut second = vec![0.; 256 * 256 * 16];
    second[(3 * 256 + 5) * 16 + 5] = 1.;
    second[(3 * 256 + 5) * 16 + 10] = 3.;
    add("head.deconv2.weight", &[256, 256, 4, 4], &second);
    for (stage, channel, scale, bias, mean, variance) in
        [(1, 3, 1.5, 0.2, 0.25, 4.), (2, 5, 0.5, -0.05, -0.1, 0.25)]
    {
        for (role, value, default) in [
            ("weight", scale, 1.),
            ("bias", bias, 0.),
            ("running_mean", mean, 0.),
            ("running_var", variance, 1.),
        ] {
            let mut v = [default; 256];
            v[channel] = value;
            add(&format!("head.batchnorm{stage}.{role}"), &[256], &v);
        }
    }
    let mut projection = [0.; 256];
    projection[5] = 2.;
    add("head.conv.weight", &[1, 256, 1, 1], &projection);
    add("head.conv.bias", &[1], &[-0.125]);
    tensors.push(SourceTensor {
        name: "head.batchnorm1.num_batches_tracked".into(),
        shape: vec![],
        dtype: "I64",
        bytes: 17i64.to_le_bytes().to_vec(),
    });
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let model = import_vitpose_heatmaps_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(
        model
            .weights
            .named_initializer("head.batchnorm1.num_batches_tracked")
            .is_none()
    );
    let x = Tensor::from_f32(&[1, 1, 5, 10], &[0.; 50]).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[("pixel_values", &x)])
        .unwrap();
    assert_eq!(out[0].shape, [1, 1, 4, 8]);
    let a = -1f32 / 1.25f32.sqrt();
    let b = 2f32 / 4.25f32.sqrt();
    let first = [2. * a, -a, 2. * b, -b, 0., 0., 0., 0.]
        .map(|x| (1.5 * (x - 0.25) / 4.00001f32.sqrt() + 0.2).max(0.));
    let wanted = (0..4)
        .flat_map(|row| {
            (0..8).map(move |col| {
                let factor = match (row % 2, col % 2) {
                    (0, 0) => 1.,
                    (1, 1) => 3.,
                    _ => 0.,
                };
                let x = first[(row / 2) * 4 + col / 2] * factor;
                2. * (0.5 * (x + 0.1) / 0.25001f32.sqrt() - 0.05).max(0.) - 0.125
            })
        })
        .collect::<Vec<_>>();
    near(
        &out[0].to_vec_f32(),
        &wanted,
        "ViTPose classic heatmap geometry and per-channel BatchNorm",
    );
}

#[test]
fn vitpose_simple_heatmaps_match_relu_half_pixel_and_padded_convolution() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"vitpose","architectures":["VitPoseForPoseEstimation"],
        "use_simple_decoder":true,"scale_factor":2,"num_labels":1,
        "backbone_config":{"model_type":"vitpose_backbone","image_size":[10,15],
            "patch_size":5,"num_channels":1,"hidden_size":2,"num_attention_heads":1,
            "out_features":["stem"],"layer_norm_eps":0.25}
    });
    let values = [1f32, -2., 0.5, -1., 3., -0.25];
    let positions = [0., 0.]
        .into_iter()
        .chain(values.into_iter().flat_map(|x| [x, -x]))
        .collect::<Vec<_>>();
    let mut kernel = [0.; 18];
    kernel[4] = 0.5;
    kernel[5] = -0.25;
    kernel[10] = 0.75;
    let tensors = [
        (
            "backbone.embeddings.patch_embeddings.projection.weight",
            vec![2, 1, 5, 5],
            &[0.; 50][..],
        ),
        (
            "backbone.embeddings.patch_embeddings.projection.bias",
            vec![2],
            &[0.; 2],
        ),
        (
            "backbone.embeddings.position_embeddings",
            vec![1, 7, 2],
            positions.as_slice(),
        ),
        ("backbone.layernorm.weight", vec![2], &[1.; 2]),
        ("backbone.layernorm.bias", vec![2], &[0.; 2]),
        ("head.conv.weight", vec![1, 2, 3, 3], &kernel),
        ("head.conv.bias", vec![1], &[0.125]),
    ]
    .map(|(name, shape, vals)| SourceTensor {
        name: name.into(),
        shape,
        dtype: "F32",
        bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    });
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let model = import_vitpose_heatmaps_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.feature_stage, 0);
    let input = Tensor::from_f32(&[2, 1, 10, 15], &[0.; 300]).unwrap();
    let outputs = session(model.graph, model.weights, "none")
        .run(&[("pixel_values", &input)])
        .unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape, [2, 1, 4, 6]);
    let sample = |channel: usize, y: i32, x: i32| {
        if !(0..4).contains(&y) || !(0..6).contains(&x) {
            return 0.;
        }
        let y = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0., 1.);
        let x = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0., 2.);
        let at = |r: usize, c: usize| {
            let v = values[r * 3 + c] * if channel == 0 { 1. } else { -1. };
            v.max(0.) / (v * v + 0.25).sqrt()
        };
        let blend = |a, b, t| a * (1. - t) + b * t;
        let i = y.floor() as usize;
        let j = x.floor() as usize;
        let k = (j + 1).min(2);
        blend(
            blend(at(i, j), at(i, k), x.fract()),
            blend(at((i + 1).min(1), j), at((i + 1).min(1), k), x.fract()),
            y.fract(),
        )
    };
    let plane = (0..4)
        .flat_map(|r| {
            (0..6).map(move |c| {
                0.125 + 0.5 * sample(0, r, c) - 0.25 * sample(0, r, c + 1)
                    + 0.75 * sample(1, r - 1, c)
            })
        })
        .collect::<Vec<_>>();
    near(
        &outputs[0].to_vec_f32(),
        &plane.repeat(2),
        "ViTPose simple heatmaps",
    );
}

#[test]
fn vitpose_backbone_returns_independently_normalized_patch_taps() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type":"vitpose_backbone","architectures":["VitPoseBackbone"],
        "image_size":[5,10],"patch_size":5,"num_channels":1,"hidden_size":2,
        "num_hidden_layers":3,"num_attention_heads":1,"mlp_ratio":2,"qkv_bias":false,
        "layer_norm_eps":0.25,"out_features":["stem","stage1"],"out_indices":[0,-3],
    });
    let mut tensors = Vec::new();
    let mut add = |name: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: name.into(),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    let mut kernel = [0.; 50];
    kernel[12] = 1.;
    kernel[37] = -0.5;
    add(
        "embeddings.patch_embeddings.projection.weight",
        &[2, 1, 5, 5],
        &kernel,
    );
    add(
        "embeddings.patch_embeddings.projection.bias",
        &[2],
        &[0.25, -0.25],
    );
    add(
        "embeddings.position_embeddings",
        &[1, 3, 2],
        &[1., -2., 0.5, 1.5, -1., 2.],
    );
    add("layernorm.weight", &[2], &[2., 0.5]);
    add("layernorm.bias", &[2], &[-0.5, 0.25]);
    for name in ["query", "key", "value"] {
        add(
            &format!("encoder.layer.0.attention.attention.{name}.weight"),
            &[2, 2],
            &[0.; 4],
        );
    }
    for name in ["layernorm_before", "layernorm_after"] {
        add(&format!("encoder.layer.0.{name}.weight"), &[2], &[1.; 2]);
        add(&format!("encoder.layer.0.{name}.bias"), &[2], &[0.; 2]);
    }
    for (role, width, input, bias) in [
        ("attention.output.dense", 2, 2, &[0.5, -0.25][..]),
        ("mlp.fc1", 4, 2, &[0.; 4][..]),
        ("mlp.fc2", 2, 4, &[-0.25, 0.75][..]),
    ] {
        add(
            &format!("encoder.layer.0.{role}.weight"),
            &[width, input],
            &[0.; 8][..width * input],
        );
        add(&format!("encoder.layer.0.{role}.bias"), &[width], bias);
    }
    let omitted = "encoder.layer.1.mlp.fc1.weight";
    add(omitted, &[4, 2], &[5.; 8]);
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let import = || {
        import_vitpose_backbone_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
    };
    let model = import().unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.stages, [0, 1]);
    assert!(model.weights.named_initializer(omitted).is_none());
    let mut x = [0.; 100];
    for (i, v) in [0., 1., -1., 2.].into_iter().enumerate() {
        x[(i / 2) * 50 + (i % 2) * 5] = v;
    }
    let x = Tensor::from_f32(&[2, 1, 5, 10], &x).unwrap();
    let output = session(model.graph, model.weights, "none")
        .run(&[("pixel_values", &x)])
        .unwrap();
    assert_eq!(output.len(), 2);
    let norm = |[a, b]: [f32; 2]| {
        let d = (a - b) * 0.5;
        let z = d / (d * d + 0.25).sqrt();
        [2. * z - 0.5, 0.25 - 0.5 * z]
    };
    for (stage, out) in output.iter().enumerate() {
        let expected = [0., 1., -1., 2.]
            .into_iter()
            .enumerate()
            .flat_map(|(i, p)| {
                let [a, b] = [[0.5, 1.5], [-1., 2.]][i % 2];
                let [r, s] = if stage == 0 { [0., 0.] } else { [0.25, 0.5] };
                norm([p + 1.25 + a + r, -0.5 * p - 2.25 + b + s])
            })
            .collect::<Vec<_>>();
        assert_eq!(out.shape, [2, 2, 2]);
        near(
            &out.to_vec_f32(),
            &expected,
            "ViTPose normalized feature tap",
        );
    }
    cfg["out_indices"] = json!([0, -2]);
    write_config(root.path(), &cfg);
    assert!(
        format!(
            "{:#}",
            import().err().expect("conflicting selection must fail")
        )
        .contains("out_features and out_indices must select the same")
    );
}

#[test]
fn vitpose_patch_stem_matches_padded_raster_reference_in_both_namespaces() {
    const IMAGE: [usize; 3] = [2, 10, 18];
    let pixels = (0..2 * 2 * 10 * 18)
        .map(|i| (i * 7 % 23) as f32 / 8. - 1.)
        .collect::<Vec<_>>();
    let weights = (0..2 * 2 * 5 * 6)
        .map(|i| (i * 3 % 11) as f32 / 16. - 0.25)
        .collect::<Vec<_>>();
    let bias = [1., -0.5];
    let positions = [3., -2., 0., 1., 1., 2., 2., 3., 3., 4., 4., 5., 5., 6.];
    let mut expected = Vec::new();
    for batch in 0..2 {
        for row in 0..2 {
            for column in 0..3 {
                for filter in 0..2 {
                    let mut result = bias[filter];
                    for channel in 0..2 {
                        for dy in 0..5 {
                            for dx in 0..6 {
                                let y = (row * 5 + dy) as isize - 2;
                                let x = (column * 6 + dx) as isize - 2;
                                if (0..10).contains(&y) && (0..18).contains(&x) {
                                    let value = pixels[((batch * 2 + channel) * 10 + y as usize)
                                        * 18
                                        + x as usize];
                                    let weight =
                                        weights[((filter * 2 + channel) * 5 + dy) * 6 + dx];
                                    result += value * weight;
                                }
                            }
                        }
                    }
                    expected.push(
                        result + positions[(row * 3 + column + 1) * 2 + filter] + positions[filter],
                    );
                }
            }
        }
    }
    let input = Tensor::from_f32(&[2, 2, 10, 18], &pixels).unwrap();
    for parent in [false, true] {
        let mut cfg = json!({
            "model_type":"vitpose_backbone","image_size":[10,18],"patch_size":[5,6],
            "num_channels":2,"hidden_size":2,
        });
        let prefix = if parent {
            cfg = json!({"model_type":"vitpose","architectures":["VitPoseForPoseEstimation"],"backbone_config":cfg});
            "backbone."
        } else {
            cfg["architectures"] = json!(["VitPoseBackbone"]);
            ""
        };
        let tensors = [
            (
                "embeddings.patch_embeddings.projection.weight",
                vec![2, 2, 5, 6],
                weights.as_slice(),
            ),
            (
                "embeddings.patch_embeddings.projection.bias",
                vec![2],
                &bias,
            ),
            ("embeddings.position_embeddings", vec![1, 7, 2], &positions),
            ("encoder.layer.0.unused", vec![1], &[0.]),
        ]
        .map(|(role, shape, values)| SourceTensor {
            name: format!("{prefix}{role}"),
            shape,
            dtype: "F32",
            bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
        let root = tempfile::tempdir().unwrap();
        let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
        let imported = import_vitpose_patch_stem_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.image_shape, IMAGE);
        assert_eq!(imported.patch_grid, [2, 3]);
        assert!(
            imported
                .weights
                .named_initializer(&format!("{prefix}encoder.layer.0.unused"))
                .is_none()
        );
        let key = format!("{prefix}embeddings.position_embeddings");
        let init = imported.weights.named_initializer(&key).unwrap();
        let WeightRef::External {
            path, offset, dims, ..
        } = init.weight()
        else {
            panic!("expected original positions");
        };
        assert_eq!((path, *offset), (&windows[&key].0, windows[&key].1));
        assert_eq!(dims, &[1, 7, 2]);
        let out = session(imported.graph, imported.weights, "none")
            .run(&[("pixel_values", &input)])
            .unwrap();
        assert_eq!(out[0].shape, [2, 6, 2]);
        near(
            &out[0].to_vec_f32(),
            &expected,
            "ViTPose padded patches and position offset",
        );
        let backbone = if parent {
            &mut cfg["backbone_config"]
        } else {
            &mut cfg
        };
        backbone["image_size"] = json!([11, 18]);
        write_config(root.path(), &cfg);
        let err = import_vitpose_patch_stem_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .err()
        .expect("incompatible convolution/position geometry must fail");
        assert!(format!("{err:#}").contains("two-pixel padding"));
    }
}
