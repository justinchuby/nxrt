use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use half::bf16;
use nxrt_ir::DataType;
use nxrt_session::{InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_exaone45_merger_checkpoint, import_exaone45_patch_stem_checkpoint,
    import_exaone45_vision_checkpoint,
};
use serde_json::json;
use std::{fs, sync::Arc};

fn encode(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
        .collect()
}

#[test]
fn exaone45_vision_switches_segments_and_restores_processor_order() {
    let root = tempfile::tempdir().unwrap();
    let mut weights = Weights::new();
    let mut add = |key: String, shape: &[usize], values: Vec<f32>| {
        weights.insert(
            key,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    let identity = |width: usize| {
        (0..width * width)
            .map(|i| (i / width == i % width) as u8 as f32)
            .collect()
    };
    add(
        "patch_embed.proj.weight".into(),
        &[8, 8, 1, 1, 1],
        identity(8),
    );
    add("merger.ln_q.weight".into(), &[8], vec![1.; 8]);
    add("merger.mlp.0.weight".into(), &[8, 8], identity(8));
    add("merger.mlp.0.bias".into(), &[8], vec![0.; 8]);
    add("merger.mlp.2.weight".into(), &[8, 8], identity(8));
    add("merger.mlp.2.bias".into(), &[8], vec![0.; 8]);
    for layer in 0..2 {
        let key = |r: &str| format!("blocks.{layer}.{r}");
        for norm in ["norm1.weight", "norm2.weight"] {
            add(key(norm), &[8], vec![1.; 8]);
        }
        add(
            key("attn.qkv.weight"),
            &[16, 8],
            identity(8).into_iter().cycle().take(128).collect(),
        );
        add(key("attn.qkv.bias"), &[16], vec![0.; 16]);
        add(key("attn.proj.weight"), &[8, 8], identity(8));
        add(key("attn.proj.bias"), &[8], vec![0.; 8]);
        for (r, out, inp) in [("gate_proj", 3, 8), ("up_proj", 3, 8), ("down_proj", 8, 3)] {
            add(
                key(&format!("mlp.{r}.weight")),
                &[out, inp],
                vec![0.; out * inp],
            );
            add(key(&format!("mlp.{r}.bias")), &[out], vec![0.; out]);
        }
    }
    let vision = json!({"model_type": "exaone4_5_vision", "hidden_size": 8, "out_hidden_size": 8,
        "spatial_merge_size": 1, "in_channels": 8, "patch_size": 1, "temporal_patch_size": 1,
        "depth": 2, "num_heads": 2, "num_key_value_heads": 1, "intermediate_size": 3,
        "window_size": 2, "fullatt_block_indexes": [1]});
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &json!({
            "model_type": "exaone4_5", "dtype": "float32",
            "vision_config": vision.clone()
        }),
        |key| Some(format!("model.visual.{key}")),
        &[("model.language_model.extra", &[1], &[1.])],
    );
    let m = import_exaone45_vision_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!(m.graph.opset_import(""), Some(29));
    assert!(
        m.weights
            .named_initializer("model.language_model.extra")
            .is_none()
    );
    let grids = [[1, 3, 3], [1, 1, 1]];
    assert!(m.prepare_inputs([10, 8], &grids, 199).is_err());
    let metadata = m.prepare_inputs([10, 8], &grids, 200).unwrap();
    assert_eq!(metadata.patch_order, [0, 1, 3, 4, 2, 5, 6, 7, 8, 9]);
    assert_eq!(metadata.merged_source_order, [0, 1, 4, 2, 3, 5, 6, 7, 8, 9]);
    assert_eq!(metadata.window_ids, [0, 0, 0, 0, 1, 1, 2, 2, 3, 4]);
    assert_eq!(metadata.frame_ids, [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    let pixels: Vec<[f32; 8]> = (0..10)
        .map(|i| std::array::from_fn(|j| ((i * 7 + j * 11 + i * j) % 29) as f32 / 13. - 1.))
        .collect();
    let norm = |x: [f32; 8]| {
        let s = (x.iter().map(|z| z * z).sum::<f32>() / 8. + 1e-6).sqrt();
        x.map(|z| z / s)
    };
    let rotate = |x: &[f32], [y, w]: [i64; 2]| {
        let (sy, cy) = (y as f32).sin_cos();
        let (sw, cw) = (w as f32).sin_cos();
        [
            x[0] * cy - x[2] * sy,
            x[1] * cw - x[3] * sw,
            x[2] * cy + x[0] * sy,
            x[3] * cw + x[1] * sw,
        ]
    };
    let mut expected: Vec<_> = metadata
        .patch_order
        .iter()
        .map(|&i| pixels[i as usize])
        .collect();
    for ids in [&metadata.window_ids, &metadata.frame_ids] {
        let norms: Vec<_> = expected.iter().copied().map(norm).collect();
        let keys: Vec<_> = norms
            .iter()
            .zip(&metadata.position_yx)
            .map(|(n, &yx)| rotate(&n[..4], yx))
            .collect();
        for (i, row) in expected.iter_mut().enumerate() {
            for head in 0..2 {
                let query = rotate(&norms[i][4 * head..], metadata.position_yx[i]);
                let scores: Vec<_> = keys
                    .iter()
                    .zip(ids)
                    .map(|(key, &id)| {
                        if id == ids[i] {
                            (query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * 0.5).exp()
                        } else {
                            0.
                        }
                    })
                    .collect();
                let sum = scores.iter().sum::<f32>();
                for j in 0..4 {
                    row[4 * head + j] += scores
                        .iter()
                        .zip(&norms)
                        .map(|(w, n)| w / sum * n[4 + j])
                        .sum::<f32>();
                }
            }
        }
    }
    let tensor1 = |v: &[i64]| Tensor::from_i64(&[v.len()], v).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph(m.graph, m.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let run = |session: &mut InferenceSession| {
        session
            .run(&[
                (
                    "pixel_values",
                    &Tensor::from_f32(&[10, 8], &pixels.concat()).unwrap(),
                ),
                (
                    "position_yx",
                    &Tensor::from_i64(&[10, 2], &metadata.position_yx.concat()).unwrap(),
                ),
                ("patch_order", &tensor1(&metadata.patch_order)),
                ("frame_ids", &tensor1(&metadata.frame_ids)),
                ("window_ids", &tensor1(&metadata.window_ids)),
                (
                    "merged_source_order",
                    &tensor1(&metadata.merged_source_order),
                ),
            ])
            .unwrap()
    };
    let output = run(&mut session);
    let standalone = tempfile::tempdir().unwrap();
    let mut vision = vision;
    vision["dtype"] = json!("float32");
    vision["architectures"] = json!(["Exaone4_5_VisionModel"]);
    write_mapped_checkpoint(
        standalone.path(),
        &weights,
        &vision,
        |key| Some(key.to_owned()),
        &[],
    );
    let stand_stem = import_exaone45_patch_stem_checkpoint(
        standalone.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    let stand_merge = import_exaone45_merger_checkpoint(
        standalone.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap();
    for (store, key) in [
        (&stand_stem.weights, "patch_embed.proj.weight"),
        (&stand_merge.weights, "merger.ln_q.weight"),
    ] {
        let weight = store.named_initializer(key).unwrap();
        assert!(store.external_mmap_provenance(weight.weight()).is_some());
    }
    let bare = import_exaone45_vision_checkpoint(
        standalone.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    let weight = bare
        .weights
        .named_initializer("blocks.0.attn.qkv.weight")
        .unwrap();
    assert!(
        bare.weights
            .external_mmap_provenance(weight.weight())
            .is_some()
    );
    let mut standalone_session = InferenceSession::builder()
        .model_graph(bare.graph, bare.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let bare = run(&mut standalone_session);
    assert_eq!(bare.len(), output.len());
    for (bare, wrapped) in bare.iter().zip(&output) {
        assert_eq!(bare.shape, wrapped.shape);
        assert_eq!(bare.as_bytes(), wrapped.as_bytes());
    }
    let check = |actual: &[f32], expected: &[f32]| {
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 2e-5, "{a} vs {b}");
        }
    };
    assert_eq!(output[0].shape, [10, 8]);
    assert_eq!(output[1].shape, [10, 8]);
    check(&output[0].to_vec_f32(), &expected.concat());
    let pooled = output[1].to_vec_f32();
    for (source_row, &window_row) in metadata.merged_source_order.iter().enumerate() {
        let x = norm(expected[window_row as usize]);
        let projected = x.map(|z| {
            let a = z / 2.0_f32.sqrt();
            let t = (1. + 0.3275911 * a.abs()).recip();
            let erf = a.signum()
                * (1.
                    - (((((1.0614054 * t - 1.4531521) * t) + 1.4214138) * t - 0.28449672) * t
                        + 0.2548296)
                        * t
                        * (-a * a).exp());
            0.5 * z * (1. + erf)
        });
        check(&pooled[source_row * 8..][..8], &projected);
    }
}

#[test]
fn exaone45_merger_reads_original_parent_shard_and_matches_bf16_arithmetic() {
    let root = tempfile::tempdir().unwrap();
    let mut config = json!({
        "model_type": "exaone4_5", "architectures": ["Exaone4_5_ForConditionalGeneration"],
        "vision_config": {"model_type": "exaone4_5_vision", "dtype": "bfloat16",
            "hidden_size": 2, "out_hidden_size": 1, "spatial_merge_size": 2,
            "in_channels": 2, "patch_size": 2, "temporal_patch_size": 2}
    });
    let cfg = root.path().join("config.json");
    fs::write(&cfg, serde_json::to_vec(&config).unwrap()).unwrap();
    let mut header = serde_json::Map::new();
    let mut index = serde_json::Map::new();
    let mut data = Vec::new();
    let w0: Vec<_> = (0..64)
        .map(|i| ((i * 3 + i / 8) % 13) as f32 / 16. - 0.375)
        .collect();
    let b0 = [0.125, -0.125, 0., 0.25, 0., -0.25, 0.5, -0.5];
    let w2 = [0.125, -0.25, 0.375, -0.5, 0.625, -0.75, 0.875, 1.];
    let patch_weights: Vec<_> = (0..32)
        .map(|i| ((i * 5 + i / 7) % 17) as f32 / 32. - 0.25)
        .collect();
    let weights: [(&str, &[usize], &[f32]); 6] = [
        ("model.visual.merger.ln_q.weight", &[2], &[0.75, 1.25]),
        ("model.visual.merger.mlp.0.weight", &[8, 8], &w0),
        ("model.visual.merger.mlp.0.bias", &[8], &b0),
        ("model.visual.merger.mlp.2.weight", &[1, 8], &w2),
        ("model.visual.merger.mlp.2.bias", &[1], &[0.125]),
        (
            "model.visual.patch_embed.proj.weight",
            &[2, 2, 2, 2, 2],
            &patch_weights,
        ),
    ];
    for (name, shape, values) in weights {
        let start = data.len();
        data.extend(encode(values));
        header.insert(
            name.into(),
            json!({"dtype":"BF16","shape":shape,"data_offsets":[start,data.len()]}),
        );
        index.insert(name.into(), json!("visual.safetensors"));
    }
    index.insert(
        "model.language_model.weight".into(),
        json!("not-needed.safetensors"),
    );
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    fs::write(
        root.path().join("visual.safetensors"),
        [(header.len() as u64).to_le_bytes().to_vec(), header, data].concat(),
    )
    .unwrap();
    fs::write(
        root.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map":index})).unwrap(),
    )
    .unwrap();
    let import = || {
        import_exaone45_merger_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let m = import().unwrap();
    assert_eq!(m.graph.opset_import(""), Some(29));
    for (name, _, values) in &weights[..5] {
        let bound = m.weights.named_initializer(name).unwrap();
        assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
        assert_eq!(m.weights.bytes(bound.weight()).unwrap(), encode(values));
    }
    assert!(m.weights.named_initializer(weights[5].0).is_none());
    let rows = [
        1., 2., -2., 0.5, 0.25, -3., 1.5, 1., 3., 1., 2., -4., 0.5, -0.25, -2., -1.,
    ];
    // Scalar RMS, affine and exact-erf GELU reference with source BF16 rounding.
    let expected = [0.91015625, 0.46875];
    let mut session = InferenceSession::builder()
        .model_graph(m.graph, m.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let input = Tensor::from_raw(DataType::BFloat16, vec![2, 4, 2], &encode(&rows)).unwrap();
    let result = session.run(&[("patch_hidden_states", &input)]).unwrap();
    assert_eq!(result[0].shape, [2, 1]);
    assert_eq!(result[0].dtype, DataType::BFloat16);
    assert_eq!(result[0].as_bytes(), encode(&expected));

    config["vision_config"]["spatial_merge_size"] = json!(3);
    fs::write(cfg, serde_json::to_vec(&config).unwrap()).unwrap();
    let err = import()
        .err()
        .expect("reject weights with mismatched grouped width");
    assert!(format!("{err:#}").contains("mlp.0.weight"));

    let import_stem = || {
        import_exaone45_patch_stem_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
    };
    let stem = import_stem().unwrap();
    assert_eq!(stem.patch_shape, [2, 2, 2, 2]);
    assert_eq!(stem.dtype, DataType::BFloat16);
    assert_eq!(stem.graph.opset_import(""), Some(29));
    let bound = stem.weights.named_initializer(weights[5].0).unwrap();
    assert!(
        stem.weights
            .external_mmap_provenance(bound.weight())
            .is_some()
    );
    assert_eq!(
        stem.weights.bytes(bound.weight()).unwrap(),
        encode(&patch_weights)
    );
    assert!(stem.weights.named_initializer(weights[0].0).is_none());
    let pixels: Vec<_> = (0..32)
        .map(|i| ((i * 7 + i / 3) % 37) as f32 / 19. - 1.)
        .collect();
    let expected: Vec<_> = pixels
        .chunks_exact(16)
        .flat_map(|row| {
            patch_weights.chunks_exact(16).map(move |projection| {
                projection
                    .iter()
                    .zip(row)
                    .map(|(w, &x)| w * bf16::from_f32(x).to_f32())
                    .sum::<f32>()
            })
        })
        .collect();
    let mut session = InferenceSession::builder()
        .model_graph(stem.graph, stem.weights)
        .execution_provider(nxrt_session::CpuExecutionProvider::unfused().unwrap())
        .build()
        .unwrap();
    let input = Tensor::from_f32(&[2, 16], &pixels).unwrap();
    let result = session.run(&[("pixel_values", &input)]).unwrap();
    assert_eq!(result[0].shape, [2, 2]);
    assert_eq!(result[0].dtype, DataType::BFloat16);
    assert_eq!(result[0].as_bytes(), encode(&expected));

    config["vision_config"]["temporal_patch_size"] = json!(1);
    fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let err = import_stem()
        .err()
        .expect("reject incorrect Conv3d time axis");
    assert!(format!("{err:#}").contains("model.visual.patch_embed.proj.weight"));
}
