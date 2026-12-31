use super::*;

pub(super) fn snapshot(kind: PatchImageModel) -> TempDir {
    snapshot_width(kind, 12)
}
pub(super) fn snapshot_width(kind: PatchImageModel, width: usize) -> TempDir {
    patch_weights(kind, width, None)
}
fn patch_weights(kind: PatchImageModel, width: usize, dropout_width: Option<usize>) -> TempDir {
    let caption = !matches!(kind, PatchImageModel::DiT);
    let video = matches!(kind, PatchImageModel::Latte { .. });
    let volume = matches!(kind, PatchImageModel::Allegro { .. });
    let d = if volume { 24 } else { 16 };
    let root = tempdir().unwrap();
    let p = root.path();
    let mut cfg = json!({"num_attention_heads":2,"attention_head_dim":8,"in_channels":2,"out_channels":4,"num_layers":2,"attention_bias":true,"sample_size":4,"patch_size":2,"activation_fn":"gelu-approximate","num_embeds_ada_norm":10,"upcast_attention":false,"norm_elementwise_affine":false,"dropout":0.0,"norm_num_groups":32});
    if caption {
        cfg["cross_attention_dim"] = json!(d);
        cfg["caption_channels"] = json!(width);
        cfg["norm_type"] = json!("ada_norm_single");
        cfg["norm_eps"] = json!(1e-6);
        if volume {
            for key in [
                "norm_num_groups",
                "upcast_attention",
                "norm_type",
                "sample_size",
                "num_embeds_ada_norm",
            ] {
                cfg.as_object_mut().unwrap().remove(key);
            }
            cfg["_class_name"] = json!("AllegroTransformer3DModel");
            cfg["attention_head_dim"] = json!(12);
            cfg["sample_height"] = json!(4);
            cfg["sample_width"] = json!(6);
            cfg["sample_frames"] = json!(2);
            cfg["patch_size_t"] = json!(1);
            cfg["interpolation_scale_t"] = json!(1.25);
            cfg["interpolation_scale_h"] = json!(2.);
            cfg["interpolation_scale_w"] = json!(1.5);
        } else if video {
            cfg["_class_name"] = json!("LatteTransformer3DModel");
            cfg["video_length"] = json!(3);
            cfg["num_embeds_ada_norm"] = json!(null);
            cfg.as_object_mut().unwrap().remove("upcast_attention");
            cfg.as_object_mut().unwrap().remove("norm_num_groups");
        } else {
            cfg["_class_name"] = json!("PixArtTransformer2DModel");
            cfg["interpolation_scale"] = json!(2);
            cfg["use_additional_conditions"] = json!(false);
            cfg["attention_type"] = json!("default");
        }
    } else {
        cfg["_class_name"] = json!("DiTTransformer2DModel");
        cfg["norm_type"] = json!("ada_norm_zero");
        cfg["norm_eps"] = json!(1e-5);
    }
    write(p, "transformer/config.json", cfg);
    named_weights(
        &p.join("transformer/diffusion_pytorch_model.safetensors"),
        "F32",
        |name, n| {
            let mut values = flow::weights(n);
            if name.contains("transformer_blocks.1.") {
                for v in &mut values {
                    *v *= -0.75;
                }
            }
            values
        },
        |tensor| {
            if let Some(w) = dropout_width {
                tensor("caption_projection.y_embedding", &[120, w]);
            }
            let mut pair = |name: &str, dims: &[usize]| {
                tensor(&format!("{name}.weight"), dims);
                tensor(&format!("{name}.bias"), &dims[..1]);
            };
            pair("pos_embed.proj", &[d, 2, 2, 2]);
            let mut block = |n: String, cross: bool| {
                for j in 1..=if cross { 2 } else { 1 } {
                    for key in ["to_q", "to_k", "to_v", "to_out.0"] {
                        pair(&format!("{n}.attn{j}.{key}"), &[d, d]);
                    }
                }
                pair(&format!("{n}.ff.net.0.proj"), &[4 * d, d]);
                pair(&format!("{n}.ff.net.2"), &[d, 4 * d]);
            };
            for i in 0..2 {
                block(format!("transformer_blocks.{i}"), caption);
                if video {
                    block(format!("temporal_transformer_blocks.{i}"), false);
                }
            }
            for n in if caption {
                vec!["adaln_single"]
            } else {
                vec!["transformer_blocks.0.norm1", "transformer_blocks.1.norm1"]
            } {
                pair(&format!("{n}.emb.timestep_embedder.linear_1"), &[d, 256]);
                pair(&format!("{n}.emb.timestep_embedder.linear_2"), &[d, d]);
                pair(&format!("{n}.linear"), &[6 * d, d]);
            }
            if caption {
                pair("caption_projection.linear_1", &[d, width]);
                pair("caption_projection.linear_2", &[d, d]);
                pair("proj_out", &[16, d]);
                tensor("scale_shift_table", &[2, d]);
                for i in 0..2 {
                    if video {
                        tensor(
                            &format!("temporal_transformer_blocks.{i}.scale_shift_table"),
                            &[6, d],
                        );
                    }
                    tensor(
                        &format!("transformer_blocks.{i}.scale_shift_table"),
                        &[6, d],
                    );
                }
            } else {
                pair("proj_out_1", &[32, 16]);
                pair("proj_out_2", &[16, 16]);
                for i in 0..2 {
                    tensor(
                        &format!(
                            "transformer_blocks.{i}.norm1.emb.class_embedder.embedding_table.weight"
                        ),
                        &[11, 16],
                    );
                }
            }
        },
    );
    root
}

pub(super) fn original_pixart(root: &Path) -> Result<Value> {
    let mut cfg: Value = read_json(&root.join("transformer/config.json"), Limits::default())?;
    cfg["_class_name"] = json!("Transformer2DModel");
    cfg["num_vector_embeds"] = Value::Null;
    for name in [
        "double_self_attention",
        "only_cross_attention",
        "use_linear_projection",
    ] {
        cfg[name] = json!(false);
    }
    write(root, "transformer/config.json", cfg.clone());
    Ok(cfg)
}

#[test]
fn original_pixart_rejects_other_transformer_layouts() -> Result<()> {
    let kind = PatchImageModel::PixArt { text_tokens: 3 };
    let root = patch_weights(kind, 12, Some(12));
    let bad = patch_weights(kind, 12, Some(8));
    original_pixart(bad.path())?;
    let dir = root.path().join("transformer");
    let cfg = original_pixart(root.path())?;
    let build = |dir: &Path, kind: PatchImageModel| {
        kind.import(
            dir,
            1,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    assert!(build(&bad.path().join("transformer"), kind).is_err());
    crate::tests::quality::assert_clean(&build(&dir, kind)?.graph);
    assert!(build(&dir, PatchImageModel::DiT).is_err());
    for (name, value) in [
        ("num_vector_embeds", json!(16)),
        ("double_self_attention", json!(true)),
        ("only_cross_attention", json!(true)),
        ("use_linear_projection", json!(true)),
        ("norm_type", json!("layer_norm")),
    ] {
        let mut changed = cfg.clone();
        changed[name] = value;
        write(&dir, "config.json", changed);
        assert!(build(&dir, kind).is_err(), "{name}");
    }
    Ok(())
}

// Diffusers 0fe91f0, two blocks, 2x2 patches. Fill each parameter and each
// non-scalar input independently with flow::weights in source order. Multiply all second-block parameters by -0.75.
#[test]
fn native_patch_transformers_match_diffusers() -> Result<()> {
    let mut comparisons = References::default();
    let golden: [[f32; 64]; 2] = [
        [
            0.6427646, -0.8401552, 0.5072048, -0.9946828, -0.5371724, 0.7994052, -0.5170452,
            0.6704664, 0.6471015, -0.5819126, 0.5147062, -0.7286527, -0.7132823, 0.8023385,
            -0.7110041, 0.6759022, -0.5346756, 0.2822745, -0.2145595, 0.153563, 0.2026, 0.4954127,
            0.2079008, 0.8349637, -0.6526759, 0.2860308, -0.3412756, 0.1468487, 0.0284735,
            0.4308596, 0.023918, 0.7936921, -0.3985566, 0.7210849, -0.3857117, 0.5888356,
            -0.530798, -0.6429743, -0.6417462, -0.3623346, -0.5833532, 0.72472, -0.5905149,
            0.5953042, -0.2362017, -0.8028716, -0.35057, -0.5409157, -0.1170978, 0.0094568,
            -0.1560946, 0.3586812, 0.003511, 0.0353278, -0.1536436, 0.0377965, 0.1492903,
            -0.0948701, 0.1444965, 0.2815227, 0.0083, -0.135861, -0.1483549, -0.1338558,
        ],
        [
            0.556479, -0.8120889, 0.4832791, -0.8895856, -0.5904808, 0.7299367, -0.5594656,
            0.6576468, 0.5817552, -0.7428126, 0.508401, -0.8135056, -0.6782618, 0.747308,
            -0.6447365, 0.6760198, -0.5573168, 0.3474387, -0.4126655, 0.279555, 0.1872048,
            0.4520311, 0.2028482, 0.6067809, -0.6037643, 0.3607569, -0.4697519, 0.2906643,
            0.1176305, 0.4306236, 0.1342212, 0.5864345, -0.3552297, 0.6432079, -0.3306911,
            0.570463, -0.5498068, -0.6690899, -0.5942696, -0.5475765, -0.4497452, 0.6645316,
            -0.4286619, 0.5922104, -0.4463871, -0.7406747, -0.5027037, -0.6326806, -0.1381192,
            -0.0193685, -0.1437441, 0.1335732, 0.1941426, 0.1107033, 0.1105655, 0.1275125,
            -0.0323878, -0.0596041, -0.0272589, 0.1001405, 0.2091825, 0.0350303, 0.1359973,
            0.0628336,
        ],
    ];
    for (kind, expected) in [
        PatchImageModel::DiT,
        PatchImageModel::PixArt { text_tokens: 3 },
    ]
    .into_iter()
    .zip(golden)
    {
        let caption = matches!(kind, PatchImageModel::PixArt { .. });
        let root = snapshot(kind);
        let dir = root.path().join("transformer");
        let build = |batch| {
            kind.import(
                &dir,
                batch,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(build(usize::MAX).is_err());
        let mut engine = package(root.path(), build(1)?.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&flow::weights(32), &[1, 2, 4, 4])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[731.], &[1])?);
        let req = if caption {
            req.with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&flow::weights(36), &[1, 3, 12])?,
            )
        } else {
            req.with_input("class_labels", Tensor::from_slice_i64(&[7], &[1])?)
        };
        let actual = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(actual.len(), expected.len());
        comparisons.compare(&actual, &expected, 2e-5, format_args!("caption={caption}"));
        let mut cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
        if caption {
            cfg["use_additional_conditions"] = json!(true);
        } else {
            cfg["patch_size"] = json!(3);
        }
        write(&dir, "config.json", cfg);
        assert!(build(1).is_err());
    }
    comparisons.finish()
}

// Diffusers 0fe91f0 LatteTransformer3DModel with temporal attention enabled.
// Two independent clips, three frames each and four spatial tokens per frame.
#[test]
fn native_latte_mixes_frames_within_each_clip() -> Result<()> {
    let mut comparisons = References::default();
    let kind = PatchImageModel::Latte { text_tokens: 3 };
    let root = snapshot(kind);
    let dir = root.path().join("transformer");
    let build = || {
        kind.import(
            &dir,
            2,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    let mut engine = package(root.path(), build()?.into_transformer()?)?;
    let mut run = |x: &[f32]| -> Result<Vec<f32>> {
        let request = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input("sample", Tensor::from_slice_f32(x, &[2, 2, 3, 4, 4])?)
        .with_input("timestep", Tensor::from_slice_f32(&[731., 127.], &[2])?)
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&flow::weights(72), &[2, 3, 12])?,
        );
        Ok(engine
            .run_pipeline_outputs(request)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?)
    };
    let mut x = flow::weights(192);
    let baseline = run(&x)?;
    let expected: [f32; 384] = [
        0.967629, -0.696625, 0.892072, -0.775541, -0.773859, 1.144763, -0.767457, 1.070777,
        0.932247, -0.500386, 0.863425, -0.590032, -0.816728, 1.098805, -0.822812, 1.030576,
        0.88052, -0.865627, 0.732675, -0.892863, -0.627825, 1.063614, -0.589256, 0.915776,
        0.869711, -0.684711, 0.728522, -0.729125, -0.708974, 1.044701, -0.659231, 0.903721,
        0.78572, -0.92333, 0.63983, -0.955034, -0.460292, 0.97475, -0.422537, 0.827348, 0.83313,
        -0.84935, 0.67665, -0.859582, -0.590255, 1.016989, -0.529655, 0.860249, -0.392473,
        0.684026, -0.176323, 0.613518, -0.688255, 0.746192, -0.719585, 0.958913, -0.455296,
        0.64988, -0.226705, 0.583433, -0.752912, 0.686866, -0.794981, 0.914341, -0.169806, 0.6016,
        0.046915, 0.479729, -0.611805, 0.921951, -0.595514, 1.094031, -0.253626, 0.571516,
        -0.012512, 0.458298, -0.705873, 0.90361, -0.69875, 1.088921, -0.066113, 0.518463, 0.146889,
        0.405891, -0.436348, 0.859726, -0.416983, 1.023263, -0.11337, 0.517168, 0.119745, 0.403318,
        -0.538666, 0.912737, -0.533936, 1.088681, -0.783923, 1.056196, -0.792828, 0.981425,
        -0.676899, -0.556578, -0.759241, -0.359459, -0.842856, 1.015526, -0.860059, 0.947001,
        -0.486124, -0.632147, -0.562779, -0.427578, -0.672643, 0.972067, -0.64091, 0.824225,
        -0.823342, -0.38322, -0.852794, -0.155382, -0.752343, 0.957206, -0.720525, 0.816121,
        -0.644553, -0.490472, -0.699361, -0.244476, -0.501039, 0.880235, -0.466232, 0.733589,
        -0.916739, -0.252821, -0.931667, -0.023464, -0.613833, 0.92506, -0.573148, 0.768449,
        -0.80932, -0.336185, -0.85193, -0.097166, -0.766919, 0.213664, -0.809236, 0.446859,
        0.442236, -0.547821, 0.355269, -0.562593, -0.615262, 0.138819, -0.662859, 0.378121,
        0.42991, -0.616499, 0.333961, -0.648717, -0.847323, 0.437252, -0.840211, 0.652614, 0.29836,
        -0.458083, 0.20306, -0.437068, -0.690737, 0.393725, -0.706218, 0.623949, 0.312505,
        -0.54602, 0.204299, -0.521018, -0.936834, 0.486448, -0.90795, 0.684112, 0.230279,
        -0.273277, 0.113679, -0.25823, -0.812283, 0.520042, -0.822489, 0.729185, 0.230853,
        -0.379638, 0.124123, -0.361684, 1.083862, -0.837215, 0.994607, -0.92237, -0.808338,
        1.285095, -0.775561, 1.204858, 1.040503, -0.619951, 0.956896, -0.703401, -0.874745,
        1.235872, -0.849417, 1.161458, 0.99351, -1.027181, 0.809582, -1.060702, -0.641562,
        1.204644, -0.567646, 1.026568, 0.978621, -0.814005, 0.810735, -0.87033, -0.745788,
        1.184506, -0.665663, 1.024224, 0.880548, -1.132829, 0.714577, -1.149931, -0.436047,
        1.093372, -0.372699, 0.932776, 0.939661, -1.021103, 0.752975, -1.046033, -0.588914,
        1.152213, -0.486006, 0.971579, -0.389024, 0.726284, -0.185751, 0.653541, -0.745012,
        0.827823, -0.764334, 1.03982, -0.455137, 0.701254, -0.253611, 0.632175, -0.838784,
        0.765279, -0.867549, 0.98231, -0.153316, 0.643924, 0.060274, 0.497449, -0.651956, 1.013294,
        -0.617261, 1.185539, -0.259369, 0.617352, -0.010691, 0.496574, -0.780465, 0.989308,
        -0.753942, 1.175015, 0.007751, 0.535624, 0.203295, 0.418695, -0.422334, 0.950084,
        -0.395774, 1.104667, -0.085997, 0.546002, 0.149709, 0.421876, -0.570213, 1.001022,
        -0.538796, 1.177152, -0.883039, 1.184478, -0.866596, 1.099733, -0.74727, -0.55756,
        -0.831331, -0.37531, -0.961805, 1.138187, -0.953149, 1.059177, -0.520077, -0.636259,
        -0.601514, -0.45875, -0.748566, 1.099077, -0.672159, 0.918075, -0.916428, -0.368348,
        -0.943821, -0.141372, -0.852772, 1.081563, -0.787525, 0.91748, -0.704835, -0.493335,
        -0.750945, -0.245802, -0.532645, 0.98696, -0.479613, 0.823677, -1.040874, -0.181006,
        -1.052338, 0.024125, -0.678321, 1.045937, -0.593319, 0.862277, -0.91272, -0.309267,
        -0.944169, -0.076263, -0.747052, 0.27119, -0.783332, 0.503897, 0.345885, -0.649068,
        0.250471, -0.643956, -0.57989, 0.179076, -0.614325, 0.413202, 0.343389, -0.748733,
        0.248839, -0.752183, -0.85089, 0.513246, -0.830058, 0.739631, 0.183147, -0.539723,
        0.083871, -0.480987, -0.667739, 0.456976, -0.678252, 0.686235, 0.219654, -0.65301,
        0.090062, -0.610764, -0.957066, 0.586008, -0.924813, 0.783812, 0.074005, -0.316056,
        -0.036253, -0.280412, -0.816885, 0.614263, -0.819472, 0.81743, 0.106799, -0.449029,
        -0.024296, -0.40522,
    ];
    assert_eq!(baseline.len(), expected.len());
    comparisons.compare(&baseline, &expected, 2e-5, format_args!("prediction"));
    for channel in x[..96].chunks_exact_mut(48) {
        for pixel in &mut channel[32..] {
            *pixel += 0.25;
        }
    }
    let changed = run(&x)?;
    assert_eq!(&changed[192..], &baseline[192..]);
    assert!(
        (0..192)
            .filter(|i| i % 48 < 16)
            .any(|i| (changed[i] - baseline[i]).abs() > 1e-4)
    );
    let mut cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
    cfg["video_length"] = json!(0);
    write(&dir, "config.json", cfg);
    assert!(build().is_err());
    comparisons.finish()
}

// Diffusers 0fe91f0, get_3d_rotary_pos_embed_allegro with full-grid
// coordinates and unequal scales. Same parameter fill as the image tests.
#[test]
fn native_allegro_rotates_rectangular_clips_and_masks_padding() -> Result<()> {
    let mut comparisons = References::default();
    let kind = PatchImageModel::Allegro { text_tokens: 3 };
    let root = snapshot(kind);
    let dir = root.path().join("transformer");
    let build = || {
        kind.import(
            &dir,
            1,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    let mut engine = package(root.path(), build()?.into_transformer()?)?;
    let mut run = |text: &[f32]| -> Result<Vec<f32>> {
        let request = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&flow::weights(96), &[1, 2, 2, 4, 6])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[731.], &[1])?)
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(text, &[1, 3, 12])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(&[1., 1., 0.], &[1, 3])?,
        );
        Ok(engine
            .run_pipeline_outputs(request)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?)
    };
    let mut text = flow::weights(36);
    let actual = run(&text)?;
    let expected: [f32; 192] = [
        0.524378, 0.642639, 0.525171, 0.680138, 0.511277, 0.693093, 0.482053, 0.25009, 0.549087,
        0.260693, 0.581935, 0.229926, 0.546678, 0.739778, 0.554563, 0.739979, 0.570304, 0.731522,
        0.654185, 0.268983, 0.630626, 0.294129, 0.640679, 0.303761, 0.518461, 0.688065, 0.535471,
        0.679097, 0.563535, 0.762677, 0.585592, 0.233483, 0.593478, 0.240911, 0.671814, 0.250483,
        0.578712, 0.726772, 0.524155, 0.642076, 0.52493, 0.679585, 0.645511, 0.308704, 0.481256,
        0.249366, 0.548328, 0.259969, -0.314245, -0.287535, -0.286703, -0.196702, -0.301349,
        -0.162187, -0.628758, -0.571219, -0.513604, -0.537237, -0.466002, -0.44271, -0.346531,
        -0.206824, -0.385169, -0.272979, -0.368106, -0.282146, -0.424269, -0.391118, -0.524142,
        -0.456273, -0.503714, -0.456574, -0.292557, -0.165653, -0.272664, -0.172196, -0.321971,
        -0.165067, -0.455658, -0.442137, -0.433294, -0.441761, -0.405019, -0.350599, -0.359505,
        -0.28716, -0.31459, -0.288138, -0.287114, -0.197387, -0.493694, -0.456412, -0.629501,
        -0.569705, -0.514361, -0.535921, -0.407928, -0.617064, -0.472904, -0.660383, -0.478765,
        -0.658672, -0.494634, -0.153893, -0.525852, -0.152883, -0.52128, -0.120179, -0.596813,
        -0.791894, -0.526205, -0.715062, -0.521917, -0.730671, -0.67291, -0.25779, -0.635949,
        -0.239753, -0.62969, -0.251478, -0.474553, -0.663475, -0.468949, -0.67711, -0.626392,
        -0.807625, -0.517336, -0.124327, -0.508692, -0.134214, -0.682337, -0.259644, -0.517616,
        -0.736622, -0.406557, -0.616054, -0.471642, -0.659447, -0.626522, -0.256972, -0.495504,
        -0.153322, -0.526373, -0.152173, -0.526469, 0.303362, -0.628368, 0.228105, -0.715002,
        0.158894, 1.067132, 1.562521, 0.947236, 1.504919, 0.824936, 1.425113, -0.578905, 0.357856,
        -0.571229, 0.343325, -0.600682, 0.32506, 0.830756, 1.50716, 0.922056, 1.560855, 0.928952,
        1.541278, -0.729777, 0.147105, -0.758639, 0.124845, -0.642399, 0.277753, 0.826305,
        1.412145, 0.826883, 1.384523, 0.830793, 1.496804, -0.616365, 0.313664, -0.527027, 0.302899,
        -0.62877, 0.227776, 0.931937, 1.529424, 1.067382, 1.562056, 0.947566, 1.5045,
    ];
    assert_eq!(actual.len(), expected.len());
    comparisons.compare(&actual, &expected, 2e-5, format_args!("prediction"));
    text[24..].fill(1.);
    assert_eq!(run(&text)?, actual);
    text[..12].fill(1.);
    assert!(
        run(&text)?
            .iter()
            .zip(actual)
            .any(|(a, b)| (a - b).abs() > 1e-4)
    );
    let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
    for (name, value) in [
        ("sample_width", json!(5)),
        ("patch_size_t", json!(2)),
        ("interpolation_scale_h", json!(0.)),
        ("sample_frames", json!(usize::MAX)),
    ] {
        let mut bad = cfg.clone();
        bad[name] = value;
        write(&dir, "config.json", bad);
        assert!(build().is_err(), "{name}");
    }
    comparisons.finish()
}
