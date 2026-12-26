use super::*;
use onnx_transformers_importer::import_llava_onevision15_patch_stem_checkpoint;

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
