use super::*;
use onnx_transformers_importer::import_sam3_vit_patch_stem_checkpoint;

#[test]
fn sam3_tiled_patch_positions_wrap_both_spatial_axes() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({"model_type":"sam3_vit_model","architectures":["Sam3ViTModel"],
        "image_size":[7,11],"pretrain_image_size":4,"patch_size":2,"num_channels":1,"hidden_size":2});
    let tensors = [
        (
            "embeddings.patch_embeddings.projection.weight",
            vec![2, 1, 2, 2],
            [1f32, 0., 0., 0., 0., 0., 0., -0.5],
        ),
        (
            "embeddings.position_embeddings",
            vec![1, 4, 2],
            [0., 1., 10., 20., 100., 200., 1000., 2000.],
        ),
    ]
    .map(|(key, shape, data)| SourceTensor {
        name: key.into(),
        shape,
        dtype: "F32",
        bytes: data.into_iter().flat_map(f32::to_le_bytes).collect(),
    });
    let windows = write_checkpoint(root.path(), &config, &tensors, true);
    let model = import_sam3_vit_patch_stem_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.patch_grid, [3, 5]);
    let key = "embeddings.position_embeddings";
    let weight = model.weights.named_initializer(key).unwrap();
    let WeightRef::External {
        path, offset, dims, ..
    } = weight.weight()
    else {
        panic!("expected original position range")
    };
    assert_eq!(
        (path, *offset, dims.as_slice()),
        (&windows[key].0, windows[key].1, &[1, 4, 2][..])
    );
    let pixels = (0..154)
        .map(|i| (i as f32 - 50.) * 0.25)
        .collect::<Vec<_>>();
    let input = Tensor::from_f32(&[2, 1, 7, 11], &pixels).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[("pixel_values", &input)])
        .unwrap();
    let table = [[0., 1.], [10., 20.], [100., 200.], [1000., 2000.]];
    let mut expected = Vec::new();
    for image in pixels.chunks_exact(77) {
        for r in 0..3 {
            for c in 0..5 {
                let [x, y] = table[(r % 2) * 2 + c % 2];
                expected.extend([
                    x + image[(2 * r) * 11 + 2 * c],
                    y - 0.5 * image[(2 * r + 1) * 11 + 2 * c + 1],
                ]);
            }
        }
    }
    assert_eq!(out[0].shape, [2, 15, 2]);
    near(
        &out[0].to_vec_f32(),
        &expected,
        "SAM3 raster offsets and periodic positions",
    );
}
