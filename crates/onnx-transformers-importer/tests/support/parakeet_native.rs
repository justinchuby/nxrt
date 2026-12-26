use super::*;
use onnx_transformers_importer::import_parakeet_subsampler_checkpoint;

#[test]
fn parakeet_tdt_subsampler_masks_after_not_before_first_convolution() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "parakeet_tdt", "architectures": ["ParakeetForTDT"], "dtype": "float32",
        "encoder_config": {"model_type": "parakeet_encoder", "hidden_size": 2,
            "num_mel_bins": 2, "subsampling_factor": 2, "subsampling_conv_channels": 1,
            "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2}
    });
    let tensors: Vec<_> = [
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
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (graph, weights) = import_parakeet_subsampler_checkpoint(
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
    let mel = Tensor::from_f32(&[1, 4, 2], &[1., 2., 4., 8., 73., 91., 99., 37.]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![1, 4], &[1, 0, 0, 0]).unwrap();
    let y = native
        .run(&[("input_features", &mel), ("attention_mask", &mask)])
        .unwrap();
    assert_eq!(y[0].shape, [1, 2, 2]);
    assert_eq!(y[0].to_vec_f32(), [10.25, -20.5, 0.25, -0.5]);
    assert_eq!(y[1].as_bytes(), [1, 0]);
}
