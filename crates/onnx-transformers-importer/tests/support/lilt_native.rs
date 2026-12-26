use super::*;
use onnx_transformers_importer::import_lilt_embeddings_checkpoint;

#[test]
fn lilt_embedding_streams_match_padding_and_box_projection_reference() {
    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type":"lilt","architectures":["LiltForTokenClassification"],
        "vocab_size":4,"hidden_size":6,"max_position_embeddings":6,"type_vocab_size":2,
        "channel_shrink_ratio":2,"max_2d_position_embeddings":4,"pad_token_id":1,
        "layer_norm_eps":0.25,"dtype":"float32"
    });
    let mut tensors = Vec::new();
    let x = [0., 1., 3., 7.];
    let y = [1., 2., 4., 8.];
    let h = [0., 1., 2., 4.];
    let w = [0., 2., 4., 8.];
    let words = (0..24)
        .map(|i| (i * 7 % 13) as f32 / 4.)
        .collect::<Vec<_>>();
    let pos = (0..36)
        .map(|i| (i * 5 % 17) as f32 / 8.)
        .collect::<Vec<_>>();
    let types = (0..12)
        .map(|i| (i * 11 % 7) as f32 / 4.)
        .collect::<Vec<_>>();
    let box_pos = (0..18)
        .map(|i| (i * 3 % 11) as f32 / 8.)
        .collect::<Vec<_>>();
    let projection = [
        [1., 0., 0.5, 0., 0., 0.],
        [0., 1., 0., 1., 0., 0.],
        [0., 0., 0., 0., 1., -0.5],
    ];
    for (role, shape, values) in [
        (
            "embeddings.word_embeddings.weight",
            vec![4, 6],
            words.as_slice(),
        ),
        (
            "embeddings.position_embeddings.weight",
            vec![6, 6],
            pos.as_slice(),
        ),
        (
            "embeddings.token_type_embeddings.weight",
            vec![2, 6],
            types.as_slice(),
        ),
        ("embeddings.LayerNorm.weight", vec![6], &[1.; 6]),
        ("embeddings.LayerNorm.bias", vec![6], &[0.; 6]),
        (
            "layout_embeddings.box_position_embeddings.weight",
            vec![6, 3],
            box_pos.as_slice(),
        ),
        (
            "layout_embeddings.x_position_embeddings.weight",
            vec![4, 1],
            &x,
        ),
        (
            "layout_embeddings.y_position_embeddings.weight",
            vec![4, 1],
            &y,
        ),
        (
            "layout_embeddings.h_position_embeddings.weight",
            vec![4, 1],
            &h,
        ),
        (
            "layout_embeddings.w_position_embeddings.weight",
            vec![4, 1],
            &w,
        ),
        (
            "layout_embeddings.box_linear_embeddings.weight",
            vec![3, 6],
            projection.as_flattened(),
        ),
        (
            "layout_embeddings.box_linear_embeddings.bias",
            vec![3],
            &[0.25, -0.25, 0.5],
        ),
        ("layout_embeddings.LayerNorm.weight", vec![3], &[1.; 3]),
        ("layout_embeddings.LayerNorm.bias", vec![3], &[0.; 3]),
    ] {
        tensors.push(SourceTensor {
            name: format!("lilt.{role}"),
            shape,
            dtype: "F32",
            bytes: values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    }
    tensors.push(SourceTensor {
        name: "lilt.embeddings.position_ids".into(),
        shape: vec![1, 6],
        dtype: "I64",
        bytes: (0i64..6).flat_map(i64::to_le_bytes).collect(),
    });
    tensors.push(SourceTensor {
        name: "classifier.weight".into(),
        shape: vec![2, 6],
        dtype: "F32",
        bytes: vec![0; 48],
    });
    let windows = write_checkpoint(root.path(), &config, &tensors, true);
    let model = import_lilt_embeddings_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(model.max_sequence_length, 4);
    assert!(
        model
            .weights
            .named_initializer("classifier.weight")
            .is_none()
    );
    let key = "lilt.layout_embeddings.box_linear_embeddings.weight";
    let initializer = model.weights.named_initializer(key).unwrap();
    let WeightRef::External {
        path, offset, dims, ..
    } = initializer.weight()
    else {
        panic!("expected external projection");
    };
    assert_eq!((path, *offset), (&windows[key].0, windows[key].1));
    assert_eq!(dims, &[3, 6]);
    let ids = [2, 1, 3];
    let segments = [1, 0, 1];
    let bbox = [[1, 0, 3, 2], [0, 0, 0, 0], [0, 1, 1, 3]];
    let text = Tensor::from_i64(&[1, 3], &ids).unwrap();
    let segment = Tensor::from_i64(&[1, 3], &segments).unwrap();
    let boxes = Tensor::from_i64(&[1, 3, 4], bbox.as_flattened()).unwrap();
    let out = session(model.graph, model.weights, "none")
        .run(&[
            ("input_ids", &text),
            ("token_type_ids", &segment),
            ("bbox", &boxes),
        ])
        .unwrap();
    let norm = |v: Vec<f32>| {
        let m = v.iter().sum::<f32>() / v.len() as f32;
        let d = (v.iter().map(|a| (a - m).powi(2)).sum::<f32>() / v.len() as f32 + 0.25).sqrt();
        v.into_iter().map(|a| (a - m) / d).collect::<Vec<_>>()
    };
    let mut wanted_text = Vec::new();
    let mut wanted_layout = Vec::new();
    for (i, p) in [2, 1, 3].into_iter().enumerate() {
        wanted_text.extend(norm(
            (0..6)
                .map(|j| {
                    words[ids[i] as usize * 6 + j]
                        + types[segments[i] as usize * 6 + j]
                        + pos[p * 6 + j]
                })
                .collect(),
        ));
        let [l, t, r, b] = bbox[i].map(|n| n as usize);
        let spatial = [x[l], y[t], x[r], y[b], h[b - t], w[r - l]];
        wanted_layout.extend(norm(
            (0..3)
                .map(|j| {
                    projection[j]
                        .iter()
                        .zip(spatial)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        + [0.25, -0.25, 0.5][j]
                        + box_pos[p * 3 + j]
                })
                .collect(),
        ));
    }
    assert_eq!(out[0].shape, [1, 3, 6]);
    assert_eq!(out[1].shape, [1, 3, 3]);
    near(&out[0].to_vec_f32(), &wanted_text, "LiLT text embeddings");
    near(
        &out[1].to_vec_f32(),
        &wanted_layout,
        "LiLT layout embeddings",
    );
}
