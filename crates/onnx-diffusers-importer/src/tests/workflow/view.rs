use super::{
    refiners::{TensorWriter, linear},
    *,
};

fn weights(t: &mut TensorWriter<'_>) {
    linear(t, "patch_embed.proj", 8, 16);
    linear(t, "patch_embed.text_proj", 10, 16);
    shared(t, 16, 36);
}
fn shared(t: &mut TensorWriter<'_>, time: usize, coords: usize) {
    for (key, input) in [("timestep", time), ("condition", coords)] {
        let n = format!("time_condition_embed.{key}_embedder");
        linear(t, &format!("{n}.linear_1"), input, 12);
        linear(t, &format!("{n}.linear_2"), 12, 12);
    }
    for i in 0..2 {
        let n = format!("transformer_blocks.{i}");
        linear(t, &format!("{n}.norm1.linear"), 12, 192);
        for axis in ["q", "k", "v", "out.0"] {
            linear(t, &format!("{n}.attn1.to_{axis}"), 16, 16);
        }
        linear(t, &format!("{n}.ff.net.0.proj"), 16, 64);
        linear(t, &format!("{n}.ff.net.2"), 64, 16);
    }
    linear(t, "norm_out.linear", 12, 32);
    linear(t, "proj_out", 16, 8);
}
#[test]
fn cogview_matches_joint_prediction_with_distinct_crop_and_target_sizes() -> Result<()> {
    let mut comparisons = References::default();
    // Diffusers 0fe91f03 eval, identical two-layer state dict, rectangular grid.
    for (v4, masked, reference) in [
        (
            false,
            false,
            [
                -0.232748, -0.5208061, 0.253873, -0.6545531, 0.5512936, -1.0807495, -0.5079185,
                -1.2448931, -0.6737446, -1.4692485, -0.8674837, -1.3096544, -0.5808041, -0.7793174,
                0.1389436, -0.912778, 0.4821322, -1.3722259, -0.2479748, -0.5874208, -0.253651,
                -1.0795392, -0.5022321, -0.95938, 0.3602749, 0.9913106, 0.2189815, 0.9331638,
                0.2628077, 0.9590346, -0.4349235, -1.059847, 0.2282458, -1.2296038, 0.4945924,
                -1.553719, 0.5114887, 0.9813271, 0.3222122, 0.8710358, 0.3634739, 0.9121721,
                -0.8750724, -1.0262501, 0.0331066, -1.4353278, 0.3584759, -1.7867088,
            ],
        ),
        (
            true,
            false,
            [
                0.7982621, 0.0970085, 0.8816698, 0.1228494, 0.8162067, 0.0686635, -1.0395088,
                -0.946197, -1.1427363, -1.052209, -1.130208, -0.8449904, 0.9432204, 0.040849,
                1.0325416, -0.0020679, 1.073328, -0.0251579, -1.2782416, -0.7815176, -1.0548089,
                -1.0130547, -1.0998673, -0.9137275, -1.1431607, 0.1568052, -1.0689249, 0.271205,
                -1.0841637, 0.1562941, 1.2514492, -0.0155923, 1.2839906, 0.0648631, 1.2728517,
                0.0955049, -0.9483914, 0.1316924, -0.9919326, 0.2122341, -1.0261009, 0.1626277,
                1.4108958, 0.2172452, 1.2809658, -0.0110292, 1.3721054, 0.0427477,
            ],
        ),
        (
            true,
            true,
            [
                0.7964239, 0.0942512, 0.8579208, 0.1044876, 0.8055493, 0.0621712, -1.0399724,
                -0.9406773, -1.1278809, -0.9901683, -1.1233728, -0.8229316, 0.9426498, 0.0345519,
                1.0305691, -0.0105487, 1.0738121, -0.0278701, -1.2831651, -0.7776755, -1.056499,
                -0.9924152, -1.1063707, -0.9148116, -1.1427491, 0.1541871, -1.0940553, 0.2275315,
                -1.0896386, 0.1426311, 1.250504, -0.0180078, 1.2785943, 0.0511635, 1.266732,
                0.0908728, -0.945402, 0.1337813, -1.0015609, 0.1969725, -1.0200613, 0.168373,
                1.410123, 0.2114633, 1.2891322, -0.0163438, 1.3720363, 0.038372,
            ],
        ),
    ] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({"_class_name":if v4{"CogView4Transformer2DModel"}else{"CogView3PlusTransformer2DModel"},"patch_size":2,"in_channels":2,"out_channels":2,"num_layers":2,"attention_head_dim":8,"num_attention_heads":2,"text_embed_dim":10,"time_embed_dim":12,"condition_dim":6,"pos_embed_max_size":4,"sample_size":6});
        if v4 {
            cfg["rope_axes_dim"] = json!([7, 11]);
        }
        write(&dir, "config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            "F32",
            distinct_weights,
            weights,
        );
        let build = || {
            CogView {
                model: if v4 {
                    CogViewModel::V4 {
                        attention_mask: masked,
                    }
                } else {
                    CogViewModel::Plus3
                },
                batch: 1,
                text_tokens: 3,
                extent: [4, 6],
            }
            .import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build()?;
        crate::tests::quality::assert_clean(&graph.graph);
        assert_eq!(
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "RotaryEmbedding")
                .count(),
            if v4 { 4 } else { 0 }
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = request(masked)?.with_input(
            "original_size",
            Tensor::from_slice_f32(&[36., 52.], &[1, 2])?,
        );
        let y = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(y.len(), reference.len());
        comparisons.compare(
            &y,
            &reference,
            4e-5,
            format_args!("v4={v4} masked={masked}"),
        );
        for (key, v) in [
            ("condition_dim", json!(5)),
            ("patch_size", json!(3)),
            ("rope_axes_dim", json!([0, 7])),
            (
                if v4 {
                    "rope_axes_dim"
                } else {
                    "pos_embed_max_size"
                },
                if v4 { json!(null) } else { json!(2) },
            ),
        ] {
            let mut bad = cfg.clone();
            bad[key] = v;
            write(&dir, "config.json", bad);
            assert!(build().is_err(), "{key}");
        }
    }
    comparisons.finish()
}

fn request(masked: bool) -> Result<PipelineGenerateRequest> {
    let mut req = PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![]),
        options: Default::default(),
    })
    .with_input(
        "sample",
        Tensor::from_slice_f32(&values(48), &[1, 2, 4, 6])?,
    )
    .with_input(
        "encoder_hidden_states",
        Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
    )
    .with_input("timestep", Tensor::from_slice_f32(&[3.51], &[1])?);
    for (key, v) in [("target_size", [32., 48.]), ("crop_coords", [1., 2.])] {
        req = req.with_input(key, Tensor::from_slice_f32(&v, &[1, 2])?);
    }
    if masked {
        req = req.with_input(
            "attention_mask",
            Tensor::from_slice_f32(&[1., 0., 1.], &[1, 3])?,
        );
    }
    Ok(req)
}

#[test]
fn glm_image_drops_prior_rows_before_biased_projection() -> Result<()> {
    let mut comparisons = References::default();
    // Diffusers 0fe91f03 CPU, GLM-Image conditional, unconditional and mixed.
    for (masked, cases) in [
        (
            false,
            vec![
                (
                    [0u8; 6],
                    [
                        0.919754, -0.225569, 0.9754395, 0.0251478, 0.9150629, -0.2044409,
                        -0.3484305, -0.8424884, -0.1835294, -0.7636557, -0.459627, -0.9331015,
                        0.3742515, -0.038707, 0.5720803, -0.0978379, 0.3690183, -0.044377,
                        0.0709576, -0.6591204, -0.1972092, -0.6566173, 0.0666977, -0.3666693,
                        -0.9087052, -0.249176, -0.6910275, -0.4070812, -0.7079442, -0.1921515,
                        0.3437324, 0.4225595, 0.1324744, 0.4975778, 0.2081905, 0.3078371,
                        -0.8240734, -0.2775021, -1.5508611, -0.0558299, -1.4745357, -0.2115893,
                        -0.6479625, -0.0617574, 0.1525559, 0.3516067, -0.3773438, 0.311009,
                    ],
                ),
                (
                    [1u8; 6],
                    [
                        0.8872488, -0.1171687, 0.9177504, -0.1194345, 0.8864679, -0.1273398,
                        -0.1898187, -0.7161862, -0.2441152, -0.7696838, -0.2743123, -0.8246354,
                        0.5329762, 0.0359569, 0.5544993, -0.0209032, 0.5521282, -0.0287319,
                        -0.134398, -0.8440112, -0.0734686, -0.5800923, -0.0924606, -0.6443546,
                        -0.8275909, -0.382728, -0.7550425, -0.3660466, -0.6318203, -0.3358352,
                        0.1317061, 0.4791416, 0.1108581, 0.4317153, 0.0079631, 0.369276,
                        -0.8335507, -0.1828411, -1.5235028, -0.1452738, -1.4706725, -0.1084626,
                        -0.3819523, -0.0102478, -0.0030357, 0.4093274, -0.0787318, 0.3512069,
                    ],
                ),
            ],
        ),
        (
            true,
            vec![(
                [0, 1, 0, 1, 0, 1],
                [
                    0.9212286, -0.2138001, 0.9348929, -0.1161486, 0.9256558, -0.189397, -0.3590564,
                    -0.8444004, -0.2631922, -0.7821325, -0.4734706, -0.9237868, 0.5419449,
                    0.0380798, 0.5781507, -0.0901908, 0.5643684, -0.0245637, -0.1449757,
                    -0.8515815, -0.2098051, -0.6529927, -0.1084716, -0.6402611, -0.9145366,
                    -0.238052, -0.7699212, -0.3406965, -0.7271241, -0.1879089, 0.3346947, 0.429679,
                    0.136572, 0.4170136, 0.2131877, 0.314885, -0.8496951, -0.161158, -1.5506911,
                    -0.0517599, -1.4843283, -0.1000343, -0.3626429, -0.0208219, 0.1528309,
                    0.3549272, -0.0528206, 0.3447878,
                ],
            )],
        ),
    ] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({"_class_name":"GlmImageTransformer2DModel","patch_size":2,"in_channels":2,"out_channels":2,"num_layers":2,"attention_head_dim":8,"num_attention_heads":2,"text_embed_dim":10,"time_embed_dim":12,"condition_dim":6,"prior_vq_quantizer_codebook_size":13});
        write(&dir, "config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            if masked { "BF16" } else { "F32" },
            distinct_weights,
            |t| {
                linear(t, "image_projector.proj", 8, 16);
                t("prior_token_embedding.weight", &[13, 16]);
                for (name, input) in [("glyph_projector", 10), ("prior_projector", 16)] {
                    linear(t, &format!("{name}.net.0.proj"), input, 16);
                    linear(t, &format!("{name}.net.2"), 16, 16);
                }
                shared(t, 12, 24);
            },
        );
        let build = || {
            CogView {
                model: CogViewModel::GlmImage {
                    attention_mask: masked,
                },
                batch: 1,
                text_tokens: 3,
                extent: [4, 6],
            }
            .import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build()?;
        crate::tests::quality::assert_clean(&graph.graph);
        let lookup = graph
            .graph
            .nodes()
            .values()
            .find(|n| n.op_type == "Gather")
            .expect("prior lookup");
        let table = lookup.inputs()[0].unwrap();
        let expected = if masked {
            nxrt_ir::DataType::BFloat16
        } else {
            nxrt_ir::DataType::Float32
        };
        assert!(
            matches!(graph.graph.initializers().get(&table),Some(nxrt_ir::WeightRef::Unresolved{dtype,..}) if *dtype==expected),
            "gather must precede widening the codebook"
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        for (drop, reference) in cases {
            let req = request(masked)?
                .with_input(
                    "prior_token_id",
                    Tensor::from_slice_i64(&[0, 2, 12, 4, 6, 10], &[1, 6])?,
                )
                .with_input(
                    "prior_token_drop",
                    Tensor::from_raw_bytes(drop.to_vec(), &[1, 6], nxrt_ir::DataType::Bool)?,
                );
            let y = engine
                .run_pipeline_outputs(req)?
                .aggregate("noise_pred")
                .unwrap()
                .to_vec_f32()?;
            assert_eq!(y.len(), reference.len());
            comparisons.compare(&y, &reference, 4e-5, format_args!("drop={drop:?}"));
        }
        for (key, v) in [
            ("prior_vq_quantizer_codebook_size", json!(0)),
            ("prior_vq_quantizer_codebook_size", json!(12)),
            ("time_embed_dim", json!(11)),
            ("rope_axes_dim", json!([7, 11])),
        ] {
            let mut bad = cfg.clone();
            bad[key] = v;
            write(&dir, "config.json", bad);
            assert!(build().is_err(), "{key}");
        }
    }
    comparisons.finish()
}
