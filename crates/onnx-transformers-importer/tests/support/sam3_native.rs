use super::*;
use onnx_transformers_importer::{
    import_sam3_vit_checkpoint, import_sam3_vit_patch_stem_checkpoint,
};

#[test]
fn sam3_tower_pads_normalized_windows_and_restores_raster_order() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({"model_type":"sam3_vit_model","image_size":3,"patch_size":1,
        "pretrain_image_size":3,"num_channels":1,"hidden_size":4,
        "num_hidden_layers":1,"num_attention_heads":1,"intermediate_size":4,
        "window_size":2,"global_attn_indexes":[],"layer_norm_eps":0.25});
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
    let id = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    add(
        "embeddings.patch_embeddings.projection.weight",
        &[4, 1, 1, 1],
        &[1., -1., 0., 0.],
    );
    add("embeddings.position_embeddings", &[1, 9, 4], &[0.; 36]);
    for norm in ["layer_norm", "layers.0.layer_norm1", "layers.0.layer_norm2"] {
        add(&format!("{norm}.weight"), &[4], &[1.; 4]);
        add(&format!("{norm}.bias"), &[4], &[0.; 4]);
    }
    for (role, values) in [
        ("attention.q_proj", [0.; 16]),
        ("attention.k_proj", [0.; 16]),
        ("attention.v_proj", id),
        ("attention.o_proj", id),
        ("mlp.fc1", [0.; 16]),
        ("mlp.fc2", [0.; 16]),
    ] {
        add(&format!("layers.0.{role}.weight"), &[4, 4], &values);
        add(&format!("layers.0.{role}.bias"), &[4], &[0.; 4]);
    }
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let model = import_sam3_vit_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let pixels = [1., 2., 3., 4., 5., 6., 7., 8., 9.];
    let input = Tensor::from_f32(
        &[2, 1, 3, 3],
        &pixels
            .into_iter()
            .chain(pixels.map(|x| -x))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[("pixel_values", &input)])
        .unwrap();
    assert_eq!(out[0].shape, [2, 9, 4]);
    let norm = |x: f32| x / (0.5 * x * x + 0.25).sqrt();
    let normed = pixels.map(norm);
    let twice = normed.map(norm);
    let windows = [
        (twice[0] + twice[1] + twice[3] + twice[4]) * 0.25,
        (twice[2] + twice[5]) * 0.25,
        (twice[6] + twice[7]) * 0.25,
        twice[8] * 0.25,
    ];
    let expected = (0..2)
        .flat_map(|b| {
            (0..9).flat_map(move |i| {
                let y = (normed[i] + windows[(i / 3 / 2) * 2 + (i % 3 / 2)])
                    * if b == 0 { 1. } else { -1. };
                [y, -y, 0., 0.]
            })
        })
        .collect::<Vec<_>>();
    near(
        &out[0].to_vec_f32(),
        &expected,
        "SAM3 local padding and residual",
    );
}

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
