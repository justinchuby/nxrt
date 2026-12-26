use super::*;
use onnx_transformers_importer::import_ovis25_patch_stem_checkpoint;

#[test]
fn ovis25_patch_stem_preserves_original_affine_kernel_and_bias_rounding() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type": "ovis2_5", "architectures": ["Ovis2_5"], "torch_dtype": "bfloat16",
        "auto_map": {"AutoConfig": "configuration_ovis2_5.Ovis2_5_Config", "AutoModelForCausalLM": "modeling_ovis2_5.Ovis2_5"},
        "vit_config": {"model_type": "siglip2_navit", "hidden_size": 2, "num_channels": 2,
            "torch_dtype": "float32", "patch_size": 2, "num_patches": -1, "temporal_patch_size": 1}
    });
    let admission = Arc::new(Admission::default());
    let mut custom = cfg.clone();
    custom["auto_map"]["AutoModelForCausalLM"] = json!("mod.CustomVision");
    write_config(root.path(), &custom);
    let Err(err) = import_ovis25_patch_stem_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    ) else {
        panic!("custom auto_map must not enter the static Ovis patch importer");
    };
    assert!(err.to_string().contains("auto_map differs"));
    cfg["vit_config"]["num_patches"] = json!(4);
    write_config(root.path(), &cfg);
    let Err(err) = import_ovis25_patch_stem_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    ) else {
        panic!("rank-two checkpoint profile must not enter the spatial convolution importer");
    };
    assert!(err.to_string().contains("num_patches <= 0"));
    assert_eq!(admission.calls.load(Ordering::SeqCst), 0);
    cfg["vit_config"]["num_patches"] = json!(-1);

    let prefix = "visual_tokenizer.vit.vision_model.embeddings";
    let weight = [
        1., 0., 0., 2., 0., -1., 0., 0., 0., -2., 0.5, 0., 1., 0., 0., 0.25,
    ];
    let bias = [0.015625, -0.625];
    let tensors = [
        SourceTensor {
            name: format!("{prefix}.patch_embedding.weight"),
            shape: vec![2, 2, 2, 2],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&weight),
        },
        SourceTensor {
            name: format!("{prefix}.position_embedding.weight"),
            shape: vec![4, 2],
            dtype: "BF16",
            bytes: vec![0; 16],
        },
        SourceTensor {
            name: format!("{prefix}.patch_embedding.bias"),
            shape: vec![2],
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&bias),
        },
    ];
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let stem = import_ovis25_patch_stem_checkpoint(
        root.path(),
        admission.clone(),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(stem.patch_shape, [2, 2, 2]);
    assert_eq!(stem.dtype, DataType::BFloat16);
    assert_eq!(admission.calls.load(Ordering::SeqCst), 1);
    for tensor in tensors.iter().step_by(2) {
        let initializer = stem.weights.named_initializer(&tensor.name).unwrap();
        let binding = initializer.weight();
        let WeightRef::External {
            path, offset, dims, ..
        } = binding
        else {
            panic!("expected external patch projection tensor {}", tensor.name);
        };
        assert_eq!(
            (path, *offset),
            (&windows[&tensor.name].0, windows[&tensor.name].1)
        );
        assert_eq!(dims, &tensor.shape);
        assert_eq!(stem.weights.bytes(binding).unwrap(), tensor.bytes);
    }
    let pixels = [
        0.991f32, 2., 3., 4., 5., 6., 7., 8., -3., 0.333, -1., 2., 0.55, 3., -2., 4.,
    ];
    let input = Tensor::from_f32(&[2, 8], &pixels).unwrap();
    let out = session(stem.graph, stem.weights, "none")
        .run(&[("pixel_values", &input)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 2]);
    let reference = pixels
        .chunks_exact(8)
        .flat_map(|row| {
            weight.chunks_exact(8).zip(bias).map(move |(w, b)| {
                row.iter()
                    .zip(w)
                    .map(|(&x, w)| half::bf16::from_f32(x).to_f32() * w)
                    .sum::<f32>()
                    + b
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(out[0].as_bytes(), voxtral_bf16_bytes(&reference));
}
