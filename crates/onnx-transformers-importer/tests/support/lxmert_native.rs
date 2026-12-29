use super::*;
use onnx_transformers_importer::import_lxmert_pretraining_checkpoint;
use onnx_transformers_importer::{
    import_lxmert_encoder_checkpoint, import_lxmert_qa_checkpoint,
    import_lxmert_region_embeddings_checkpoint,
};

#[test]
fn lxmert_encoder_crosses_both_original_streams_with_distinct_key_masks() {
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"lxmert","hidden_size":3,"visual_feat_dim":3,"visual_pos_dim":3,
        "vocab_size":3,"max_position_embeddings":4,"type_vocab_size":1,
        "num_attention_heads":1,"intermediate_size":3,"l_layers":0,"r_layers":0,"x_layers":1
    });
    let words = [[1f32, -1., 0.], [0., 1., -1.], [-1., 0., 1.]];
    let identity = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
    let zeros = [0.; 9];
    let mut tensors = Vec::new();
    let mut emit = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        tensors.push(SourceTensor {
            name: format!("lxmert.{key}"),
            shape: shape.to_vec(),
            dtype: "F32",
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    };
    emit(
        "embeddings.word_embeddings.weight",
        &[3, 3],
        words.as_flattened(),
    );
    emit("embeddings.position_embeddings.weight", &[4, 3], &[0.; 12]);
    emit("embeddings.token_type_embeddings.weight", &[1, 3], &[0.; 3]);
    for (base, matrix) in [
        ("encoder.visn_fc.visn_fc", &identity),
        ("encoder.visn_fc.box_fc", &identity),
        ("pooler.dense", &identity),
    ] {
        emit(&format!("{base}.weight"), &[3, 3], matrix);
        emit(&format!("{base}.bias"), &[3], &[0.; 3]);
    }
    for base in [
        "embeddings.LayerNorm",
        "encoder.visn_fc.visn_layer_norm",
        "encoder.visn_fc.box_layer_norm",
    ] {
        emit(&format!("{base}.weight"), &[3], &[1.; 3]);
        emit(&format!("{base}.bias"), &[3], &[0.; 3]);
    }
    let prefix = "encoder.x_layers.0";
    for (name, qkv, cross) in [
        ("visual_attention", "att", true),
        ("lang_self_att", "self", false),
        ("visn_self_att", "self", false),
    ] {
        for (role, matrix) in [
            (format!("{qkv}.query"), &zeros),
            (format!("{qkv}.key"), &zeros),
            (format!("{qkv}.value"), &identity),
            (
                "output.dense".into(),
                if cross { &identity } else { &zeros },
            ),
        ] {
            let stem = format!("{prefix}.{name}.{role}");
            emit(&format!("{stem}.weight"), &[3, 3], matrix);
            emit(&format!("{stem}.bias"), &[3], &[0.; 3]);
        }
        emit(
            &format!("{prefix}.{name}.output.LayerNorm.weight"),
            &[3],
            &[1.; 3],
        );
        emit(
            &format!("{prefix}.{name}.output.LayerNorm.bias"),
            &[3],
            &[0.; 3],
        );
    }
    for stream in ["lang", "visn"] {
        for component in ["inter", "output"] {
            let stem = format!("{prefix}.{stream}_{component}.dense");
            emit(&format!("{stem}.weight"), &[3, 3], &zeros);
            emit(&format!("{stem}.bias"), &[3], &[0.; 3]);
        }
        emit(
            &format!("{prefix}.{stream}_output.LayerNorm.weight"),
            &[3],
            &[1.; 3],
        );
        emit(
            &format!("{prefix}.{stream}_output.LayerNorm.bias"),
            &[3],
            &[0.; 3],
        );
    }
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let model = import_lxmert_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let norm = |v: [f32; 3]| {
        let m = v.iter().sum::<f32>() / 3.;
        let d = (v.iter().map(|a| (a - m).powi(2)).sum::<f32>() / 3. + 1e-12).sqrt();
        v.map(|a| (a - m) / d)
    };
    let text = [norm(words[0]), norm(words[1])];
    let image = [norm(words[2]), norm(words[0]), norm(words[1])];
    let average = |a: [f32; 3], b: [f32; 3]| std::array::from_fn(|i| (a[i] + b[i]) * 0.5);
    let cross = |a: [f32; 3], b: [f32; 3]| norm(norm(norm(std::array::from_fn(|i| a[i] + b[i]))));
    let expected_text = [image[0], image[1]].map(|ctx| text.map(|x| cross(x, ctx)));
    let expected_vision =
        [average(text[0], text[1]), text[1]].map(|ctx| image.map(|x| cross(x, ctx)));
    let expected_pool = expected_text.map(|rows| rows[0].map(f32::tanh));
    let ids = Tensor::from_i64(&[2, 2], &[0, 1, 0, 1]).unwrap();
    let tt = Tensor::from_i64(&[2, 2], &[0; 4]).unwrap();
    let tm = Tensor::from_i64(&[2, 2], &[0, 0, 0, 1]).unwrap();
    let vm = Tensor::from_i64(&[2, 3], &[1, 0, 0, 0, 1, 0]).unwrap();
    let v = [words[2], words[0], words[1]].concat().repeat(2);
    let feats = Tensor::from_f32(&[2, 3, 3], &v).unwrap();
    assert_graph(&model.graph);
    let out = session(model.graph, model.weights, "none")
        .run(&[
            ("input_ids", &ids),
            ("token_type_ids", &tt),
            ("attention_mask", &tm),
            ("visual_feats", &feats),
            ("visual_pos", &feats),
            ("visual_attention_mask", &vm),
        ])
        .unwrap();
    for (actual, shape, expected) in [
        (
            &out[0],
            vec![2, 2, 3],
            expected_text.as_flattened().as_flattened(),
        ),
        (
            &out[1],
            vec![2, 3, 3],
            expected_vision.as_flattened().as_flattened(),
        ),
        (&out[2], vec![2, 3], expected_pool.as_flattened()),
    ] {
        assert_eq!(actual.shape, shape);
        near(&actual.to_vec_f32(), expected, "LXMERT coupled output");
    }

    assert!(
        import_lxmert_qa_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default()
        )
        .is_err()
    );
    let qa = tempfile::tempdir().unwrap();
    let mut cfg = cfg;
    cfg["architectures"] = json!(["LxmertForQuestionAnswering"]);
    cfg["num_qa_labels"] = json!(2);
    for (role, shape, vals) in [
        ("logit_fc.0.weight", vec![6, 3], &[0f32; 18][..]),
        ("logit_fc.0.bias", vec![6], &[0., 1., -1., 0., 0., 0.]),
        ("logit_fc.2.weight", vec![6], &[1.; 6]),
        ("logit_fc.2.bias", vec![6], &[0.; 6]),
        (
            "logit_fc.3.weight",
            vec![2, 6],
            &[0., 2., 0., 0., 0., 0., 0., 0., -1., 0., 0., 0.],
        ),
        ("logit_fc.3.bias", vec![2], &[0.25, -0.5]),
    ] {
        tensors.push(SourceTensor {
            name: format!("answer_head.{role}"),
            shape,
            dtype: "F32",
            bytes: vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    }
    let windows = write_checkpoint(qa.path(), &cfg, &tensors, true);
    let model = import_lxmert_qa_checkpoint(
        qa.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let key = "answer_head.logit_fc.3.weight";
    let weight = model.weights.named_initializer(key).unwrap();
    let WeightRef::External { path, offset, .. } = weight.weight() else {
        panic!("expected original QA head weight")
    };
    assert_eq!((path, *offset), (&windows[key].0, windows[key].1));
    assert_graph(&model.graph);
    let out = session(model.graph, model.weights, "none")
        .run(&[
            ("input_ids", &ids),
            ("token_type_ids", &tt),
            ("attention_mask", &tm),
            ("visual_feats", &feats),
            ("visual_pos", &feats),
            ("visual_attention_mask", &vm),
        ])
        .unwrap();
    let a = [0f32, 0.8413448, -0.15865526, 0., 0., 0.];
    let mean = a.iter().sum::<f32>() / 6.;
    let sd = (a.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / 6. + 1e-12).sqrt();
    let row = [2. * (a[1] - mean) / sd + 0.25, -(a[2] - mean) / sd - 0.5];
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].shape, [2, 2]);
    near(
        &out[0].to_vec_f32(),
        &row.repeat(2),
        "LXMERT QA GELU and learned answer offsets",
    );

    let pretrain = tempfile::tempdir().unwrap();
    cfg["architectures"] = json!(["LxmertForPreTraining"]);
    cfg["task_qa"] = json!(false);
    cfg["hidden_act"] = json!("relu");
    for (role, shape, vals) in [
        ("predictions.transform.dense.weight", vec![3, 3], &zeros[..]),
        ("predictions.transform.dense.bias", vec![3], &[1., -2., 3.]),
        ("predictions.transform.LayerNorm.weight", vec![3], &[1.; 3]),
        ("predictions.transform.LayerNorm.bias", vec![3], &[0.; 3]),
        ("predictions.bias", vec![3], &[0.25, -0.5, 1.]),
        (
            "predictions.decoder.weight",
            vec![3, 3],
            words.as_flattened(),
        ),
        (
            "seq_relationship.weight",
            vec![2, 3],
            &[1., 0., 0., 0., 1., 0.],
        ),
        ("seq_relationship.bias", vec![2], &[0.25, -0.5]),
    ] {
        tensors.push(SourceTensor {
            name: format!("cls.{role}"),
            shape,
            dtype: "F32",
            bytes: vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
        });
    }
    write_checkpoint(pretrain.path(), &cfg, &tensors, true);
    let import = || {
        import_lxmert_pretraining_checkpoint(
            pretrain.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
    };
    {
        let model = import().unwrap_or_else(|e| panic!("{e:#}"));
        assert!(
            model
                .weights
                .named_initializer("lxmert.embeddings.word_embeddings.weight")
                .is_some()
        );
        assert!(
            model
                .weights
                .named_initializer("cls.predictions.decoder.weight")
                .is_none()
        );
        assert!(
            model
                .weights
                .named_initializer("answer_head.logit_fc.3.weight")
                .is_none()
        );
        assert_graph(&model.graph);
        let out = session(model.graph, model.weights, "none")
            .run(&[
                ("input_ids", &ids),
                ("token_type_ids", &tt),
                ("attention_mask", &tm),
                ("visual_feats", &feats),
                ("visual_pos", &feats),
                ("visual_attention_mask", &vm),
            ])
            .unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].shape, [2, 2, 3]);
        assert_eq!(out[1].shape, [2, 2]);
        assert!(out[2].shape.is_empty());
        let h = norm([1., 0., 3.]);
        let expected = [h[0] - h[1] + 0.25, h[1] - h[2] - 0.5, h[2] - h[0] + 1.];
        near(
            &out[0].to_vec_f32(),
            &expected.repeat(4),
            "LXMERT tied prediction scores",
        );
        let relation = expected_pool.map(|p| [p[0] + 0.25, p[1] - 0.5]);
        near(
            &out[1].to_vec_f32(),
            relation.as_flattened(),
            "LXMERT image-text relationship",
        );
        near(
            &out[2].to_vec_f32(),
            &[expected_pool[0][0]],
            "LXMERT no-QA placeholder",
        );
    }
    tensors
        .iter_mut()
        .find(|x| x.name == "cls.predictions.decoder.weight")
        .unwrap()
        .bytes[..4]
        .copy_from_slice(&5f32.to_le_bytes());
    write_checkpoint(pretrain.path(), &cfg, &tensors, true);
    let error = import().err().expect("conflicting tied weight must fail");
    assert!(format!("{error:#}").contains("restore the original checkpoint alias"));
}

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
        assert_graph(&model.graph);
        let out = session(model.graph, model.weights, "none")
            .run(&[("visual_feats", &visual), ("visual_pos", &pos)])
            .unwrap();
        assert_eq!(out[0].shape, [2, 2, 3]);
        near(&out[0].to_vec_f32(), &want, "LXMERT region embeddings");
    }
}

fn assert_graph(graph: &nxrt_ir::Graph) {
    super::quality::assert_clean(graph);
    assert!(graph.nodes().values().all(|node| node.op_type != "Softmax"));
}
