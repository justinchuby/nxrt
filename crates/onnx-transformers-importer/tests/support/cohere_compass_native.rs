use super::*;
use onnx_transformers_importer::import_cohere_compass_patch_stem_checkpoint;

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
