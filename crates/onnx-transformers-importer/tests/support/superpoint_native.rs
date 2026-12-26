use super::*;
use onnx_transformers_importer::import_superpoint_dense_checkpoint;

#[test]
fn superpoint_dense_keeps_dustbin_denominator_shuffle_order_and_descriptor_norm() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"superpoint", "architectures":["SuperPointModel"],
        "encoder_hidden_sizes":[1,1,1,1],"decoder_hidden_size":1,
        "keypoint_decoder_dim":65,"descriptor_decoder_dim":2,"torch_dtype":"float32"
    });
    let mut tensors = Vec::new();
    let mut conv = |name: &str, k: usize, w: &[f32], b: &[f32]| {
        for (suffix, shape, data) in [
            ("weight", vec![b.len(), 1, k, k], w),
            ("bias", vec![b.len()], b),
        ] {
            tensors.push(SourceTensor {
                name: format!("{name}.{suffix}"),
                shape,
                dtype: "F32",
                bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
            });
        }
    };
    let eye = [0., 0., 0., 0., 1., 0., 0., 0., 0.];
    for i in 0..4 {
        conv(&format!("encoder.conv_blocks.{i}.conv_a"), 3, &eye, &[0.]);
        conv(&format!("encoder.conv_blocks.{i}.conv_b"), 3, &eye, &[0.]);
    }
    conv("keypoint_decoder.conv_score_a", 3, &eye, &[0.]);
    let mut score_bias = [0.; 65];
    score_bias[10] = 2f32.ln();
    score_bias[64] = 3f32.ln();
    conv("keypoint_decoder.conv_score_b", 1, &[0.; 65], &score_bias);
    conv("descriptor_decoder.conv_descriptor_a", 3, &eye, &[0.]);
    conv(
        "descriptor_decoder.conv_descriptor_b",
        1,
        &[3., 0.],
        &[0., 4.],
    );
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    let (graph, weights) = import_superpoint_dense_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let key = "keypoint_decoder.conv_score_b.weight";
    let idx = weights.named_initializer(key).unwrap();
    let WeightRef::External {
        path, offset, dims, ..
    } = idx.weight()
    else {
        panic!("expected external score weight");
    };
    assert_eq!((path, *offset), (&windows[key].0, windows[key].1));
    assert_eq!(dims, &[65, 1, 1, 1]);
    let mut pixels = vec![99.; 3 * 9 * 17];
    for row in pixels[..9 * 17].chunks_exact_mut(17) {
        row[..8].fill(1.);
        row[8..16].fill(2.);
    }
    let x = Tensor::from_f32(&[1, 3, 9, 17], &pixels).unwrap();
    let out = session(graph, weights, "none")
        .run(&[("pixel_values", &x)])
        .unwrap();
    assert_eq!(out[0].shape, [1, 1, 8, 16]);
    let mut expected = vec![1. / 68.; 128];
    for cell in 0..2 {
        expected[16 + 2 + 8 * cell] = 2. / 68.;
    }
    near(
        &out[0].to_vec_f32(),
        &expected,
        "SuperPoint dense score offsets",
    );
    assert_eq!(out[1].shape, [1, 2, 1, 2]);
    let d = 52f32.sqrt();
    near(
        &out[1].to_vec_f32(),
        &[0.6, 6. / d, 0.8, 4. / d],
        "SuperPoint dense descriptors",
    );
}
