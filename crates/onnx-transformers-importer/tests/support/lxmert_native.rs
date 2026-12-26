use super::*;
use onnx_transformers_importer::import_lxmert_region_embeddings_checkpoint;

#[test]
fn lxmert_region_embeddings_average_independent_affine_norms() {
    let feats = [1., 2., 2., -1., 0., 4., 2., 3.];
    let boxes = [1., -1., 2., 4.];
    let visual = Tensor::from_f32(&[2, 2, 2], &feats).unwrap();
    let pos = Tensor::from_f32(&[2, 2, 1], &boxes).unwrap();
    let norm = |v: [f32; 3], scale: [f32; 3], offset: [f32; 3]| {
        let m = v.iter().sum::<f32>() / 3.;
        let s = (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / 3. + 1e-12).sqrt();
        std::array::from_fn::<_, 3, _>(|i| (v[i] - m) / s * scale[i] + offset[i])
    };
    let want = feats
        .chunks_exact(2)
        .zip(boxes)
        .flat_map(|(a, b)| {
            let r = norm(
                [a[0] + 0.5, 2. * a[1], a[0] - a[1] - 0.25],
                [2., 1., 0.5],
                [0., 0.25, -0.5],
            );
            let p = norm([b, 2. * b + 0.5, -b], [0.5, 1.5, 2.], [-0.5, 0., 0.75]);
            std::array::from_fn::<_, 3, _>(|i| (r[i] + p[i]) * 0.5)
        })
        .collect::<Vec<_>>();
    for (prefix, arch) in [("", "LxmertModel"), ("lxmert.", "LxmertForPreTraining")] {
        let cfg = json!({"model_type":"lxmert","architectures":[arch],"hidden_size":3,
            "visual_feat_dim":2,"visual_pos_dim":1});
        let root = tempfile::tempdir().unwrap();
        let mut tensors = [
            (
                "visn_fc.weight",
                vec![3, 2],
                &[1f32, 0., 0., 2., 1., -1.][..],
            ),
            ("visn_fc.bias", vec![3], &[0.5, 0., -0.25]),
            ("visn_layer_norm.weight", vec![3], &[2., 1., 0.5]),
            ("visn_layer_norm.bias", vec![3], &[0., 0.25, -0.5]),
            ("box_fc.weight", vec![3, 1], &[1., 2., -1.]),
            ("box_fc.bias", vec![3], &[0., 0.5, 0.]),
            ("box_layer_norm.weight", vec![3], &[0.5, 1.5, 2.]),
            ("box_layer_norm.bias", vec![3], &[-0.5, 0., 0.75]),
        ]
        .map(|(role, shape, values)| SourceTensor {
            name: format!("{prefix}encoder.visn_fc.{role}"),
            shape,
            dtype: "F32",
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        })
        .into_iter()
        .collect::<Vec<_>>();
        tensors.push(SourceTensor {
            name: "unrelated.weight".into(),
            shape: vec![1],
            dtype: "F32",
            bytes: vec![0; 4],
        });
        let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
        let model = import_lxmert_region_embeddings_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!([model.visual_feat_dim, model.visual_pos_dim], [2, 1]);
        assert!(
            model
                .weights
                .named_initializer("unrelated.weight")
                .is_none()
        );
        let key = format!("{prefix}encoder.visn_fc.box_fc.weight");
        let weight = model.weights.named_initializer(&key).unwrap();
        let WeightRef::External {
            path, offset, dims, ..
        } = weight.weight()
        else {
            panic!("expected original projection");
        };
        assert_eq!((path, *offset), (&windows[&key].0, windows[&key].1));
        assert_eq!(dims, &[3, 1]);
        let out = session(model.graph, model.weights, "none")
            .run(&[("visual_feats", &visual), ("visual_pos", &pos)])
            .unwrap();
        assert_eq!(out[0].shape, [2, 2, 3]);
        near(&out[0].to_vec_f32(), &want, "LXMERT region embeddings");
    }
}
