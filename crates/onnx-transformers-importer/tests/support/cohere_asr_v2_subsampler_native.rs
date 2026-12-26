use super::*;
use onnx_transformers_importer::import_cohere_asr_v2_subsampler_checkpoint;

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
