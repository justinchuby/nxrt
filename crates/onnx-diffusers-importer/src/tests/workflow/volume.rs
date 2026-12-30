use super::*;
use refiners::TensorWriter;
fn filter(t: &mut TensorWriter<'_>, name: &str, i: usize, o: usize, k: usize) {
    t(&format!("{name}.weight"), &[o, i, k, k, k]);
    t(&format!("{name}.bias"), &[o]);
}
fn modulation(t: &mut TensorWriter<'_>, name: &str, c: usize) {
    for p in ["weight", "bias"] {
        t(&format!("{name}.norm_layer.{p}"), &[c]);
    }
    for p in ["conv_y", "conv_b"] {
        filter(t, &format!("{name}.{p}.conv"), 2, c, 1);
    }
}
fn weights(t: &mut TensorWriter<'_>) {
    filter(t, "decoder.conv_in.conv", 2, 4, 3);
    for (prefix, i, o) in [
        ("mid_block", 4, 4),
        ("up_blocks.0", 4, 4),
        ("up_blocks.1", 4, 2),
    ] {
        for j in 0..2 {
            let n = format!("decoder.{prefix}.resnets.{j}");
            let input = if j == 0 { i } else { o };
            if input != o {
                filter(t, &format!("{n}.conv_shortcut"), input, o, 1);
            }
            for (l, c) in [(1, input), (2, o)] {
                modulation(t, &format!("{n}.norm{l}"), c);
                filter(t, &format!("{n}.conv{l}.conv"), c, o, 3);
            }
        }
    }
    t(
        "decoder.up_blocks.0.upsamplers.0.conv.weight",
        &[4, 4, 3, 3],
    );
    t("decoder.up_blocks.0.upsamplers.0.conv.bias", &[4]);
    modulation(t, "decoder.norm_out", 2);
    filter(t, "decoder.conv_out.conv", 2, 3, 3);
}

fn fixture(dir: &std::path::Path) -> serde_json::Value {
    let cfg = json!({"_class_name":"AutoencoderKLCogVideoX","act_fn":"silu","block_out_channels":[2,4],
 "down_block_types":["CogVideoXDownBlock3D","CogVideoXDownBlock3D"],"up_block_types":["CogVideoXUpBlock3D","CogVideoXUpBlock3D"],
 "latent_channels":2,"in_channels":3,"out_channels":3,"layers_per_block":1,"norm_num_groups":1,"norm_eps":1e-6,"force_upcast":true,
 "scaling_factor":1.1,"use_quant_conv":false,"use_post_quant_conv":false,"temporal_compression_ratio":2});
    write(dir, "config.json", cfg.clone());
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        |k, n| {
            let mut v = distinct_weights(k, n);
            if k.ends_with("norm_layer.weight") || k.ends_with("conv_y.conv.bias") {
                v.iter_mut().for_each(|x| *x += 1.);
            }
            if k.ends_with("weight") && !k.ends_with("norm_layer.weight") {
                v.iter_mut().for_each(|x| *x *= 0.25);
            }
            v
        },
        |t| weights(t),
    );
    cfg
}

#[test]
fn causal_video_decoder_matches_windowed_reference() -> Result<()> {
    let root = tempdir()?;
    let dir = root.path().join("vae");
    let mut cfg = fixture(&dir);
    let import = |t| {
        import_cogvideo_decoder(
            &dir,
            [t, 1, 2],
            Limits::default(),
            WeightLimits::default(),
            nxrt_mobius::builder::Limits {
                max_nodes: 10000,
                max_inline_bytes: 1000000,
            },
            Arc::new(Admission),
        )
    };
    // Diffusers 0.44.0 AutoencoderKLCogVideoX.decode, channel zero, pixel (0,1)
    // on every frame. Include both sides of each normalization boundary.
    for (t, reference) in [
        (1, &[-0.22205605f32][..]),
        (
            4,
            &[
                -0.22731984,
                -0.22731984,
                -0.22783649,
                -0.22253664,
                -0.23418751,
                -0.21651492,
                -0.24381848,
                -0.21295528,
            ],
        ),
        (
            5,
            &[
                -0.22989984,
                -0.23044859,
                -0.22511189,
                -0.24077624,
                -0.21348594,
                -0.24692103,
                -0.22384334,
                -0.22933231,
                -0.24660856,
            ],
        ),
    ] {
        let graph = import(t)?;
        let out = tempdir()?;
        let mut engine = package(out.path(), graph.component.into_video_decoder()?)?;
        let req =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input(
                    "latent",
                    Tensor::from_slice_f32(&data(4 * t), &[1, 2, t as i64, 1, 2])?,
                );
        let output = engine.run_pipeline_outputs(req)?;
        let video = output.aggregate("video").unwrap();
        assert_eq!(video.shape(), &[1, 3, reference.len() as i64, 2, 4]);
        let y = video.to_vec_f32()?;
        for (f, &expected) in reference.iter().enumerate() {
            let actual = y[f * 8 + 1];
            assert!(
                (actual - expected).abs() < 2e-5,
                "{t} frames, output {f}: {actual} vs {expected}"
            );
        }
    }
    assert!(import(0).is_err());
    cfg["temporal_compression_ratio"] = json!(3);
    write(&dir, "config.json", cfg);
    assert!(
        import(5)
            .err()
            .unwrap()
            .to_string()
            .contains("temporal compression")
    );
    Ok(())
}

#[test]
fn video_caption_sampling_and_decode_share_one_request() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    fixture(&root.join("vae"));
    write(
        root,
        "model_index.json",
        json!({"_class_name":"CogVideoXPipeline","vae":["diffusers","AutoencoderKLCogVideoX"],"transformer":["diffusers","CogVideoXTransformer3DModel"],"scheduler":["diffusers","CogVideoXDDIMScheduler"],"text_encoder":["transformers","T5EncoderModel"],"tokenizer":["transformers","T5Tokenizer"]}),
    );
    write(
        &root.join("scheduler"),
        "scheduler_config.json",
        json!({"_class_name":"CogVideoXDDIMScheduler","beta_end":0.012,"beta_schedule":"scaled_linear","beta_start":0.00085,"clip_sample":false,"num_train_timesteps":1000,"prediction_type":"v_prediction","rescale_betas_zero_snr":true,"set_alpha_to_one":true,"snr_shift_scale":3.0,"steps_offset":0,"timestep_spacing":"trailing"}),
    );
    let dir = root.join("transformer");
    write(
        &dir,
        "config.json",
        json!({"_class_name":"CogVideoXTransformer3DModel","in_channels":2,"out_channels":2,"num_attention_heads":2,"attention_head_dim":16,"time_embed_dim":12,"text_embed_dim":10,"num_layers":2,"sample_width":6,"sample_height":4,"patch_size":2,"flip_sin_to_cos":true,"freq_shift":0,"activation_fn":"gelu-approximate","timestep_activation_fn":"silu","norm_elementwise_affine":true,"norm_eps":1e-5,"attention_bias":true,"sample_frames":5,"temporal_compression_ratio":2,"max_text_seq_length":3,"spatial_interpolation_scale":1.875,"temporal_interpolation_scale":1.0,"use_rotary_positional_embeddings":false,"use_learned_positional_embeddings":false}),
    );
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |t| joint::weights(t, false, false, 2),
    );
    let import = |pixels| {
        let mut o = media_options(NoiseInput::Supplied, 1, 4);
        o.latent_height = Some(2);
        o.latent_width = Some(4);
        o.max_output_pixels = pixels;
        o.guidance_scale = Some(3.);
        import_conditioned_video(root, 3, Arc::new(Admission), o)
    };
    assert!(import(159).is_err());
    let mut engine = package(root, import(160)?)?;
    let req = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
        .with_input(
            "noise",
            Tensor::from_slice_f32(&distinct_weights("noise", 48), &[1, 3, 2, 2, 4])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&distinct_weights("text", 60), &[2, 3, 10])?,
        )
        .with_input("steps", Tensor::from_slice_i64(&[2], &[])?);
    let result = engine.run_pipeline_outputs(req)?;
    let video = result.aggregate("video").unwrap();
    assert_eq!(video.shape(), &[5, 3, 4, 8]);
    let data = video.to_vec_f32()?;
    assert!(data.iter().all(|x| (0.0..=1.0).contains(x)));
    // Diffusers 0.44.0 FP32, two trailing DDIM steps with CFG 3.
    // Pixel (0, 1) from all three channels across the causal boundary.
    for (c, reference) in [
        [0.4132533, 0.41294825, 0.41416577, 0.41099012, 0.41269746],
        [0.3345422, 0.33505875, 0.33515322, 0.33139795, 0.33927506],
        [0.3727532, 0.37367186, 0.374175, 0.3696654, 0.37636358],
    ]
    .into_iter()
    .enumerate()
    {
        for (t, expected) in reference.into_iter().enumerate() {
            let actual = data[(t * 3 + c) * 32 + 1];
            assert!(
                (actual - expected).abs() < 2e-5,
                "frame {t} channel {c}: {actual} vs {expected}"
            );
        }
    }
    let calls = engine.component_invocations();
    for key in ["transformer", "guidance", "solver"] {
        assert_eq!(calls[key], 2);
    }
    for key in ["sampling_grid", "vae", "unscale"] {
        assert_eq!(calls[key], 1);
    }
    Ok(())
}
