use super::{
    refiners::{TensorWriter, linear},
    *,
};

fn weights(t: &mut TensorWriter<'_>) {
    linear(t, "patch_embed.proj", 8, 16);
    linear(t, "patch_embed.text_proj", 10, 16);
    for (key, input) in [("timestep", 16), ("condition", 36)] {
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
        for (key, v) in [
            ("original_size", [36., 52.]),
            ("target_size", [32., 48.]),
            ("crop_coords", [1., 2.]),
        ] {
            req = req.with_input(key, Tensor::from_slice_f32(&v, &[1, 2])?);
        }
        if masked {
            req = req.with_input(
                "attention_mask",
                Tensor::from_slice_f32(&[1., 0., 1.], &[1, 3])?,
            );
        }
        let y = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(y.len(), reference.len());
        for (i, (a, b)) in y.iter().zip(reference).enumerate() {
            assert!(
                (a - b).abs() < 4e-5,
                "v4={v4} masked={masked} at {i}: {a} vs {b}"
            );
        }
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
    Ok(())
}
