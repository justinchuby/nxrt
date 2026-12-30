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

#[test]
fn causal_video_decoder_matches_windowed_reference() -> Result<()> {
    let root = tempdir()?;
    let dir = root.path().join("vae");
    let mut cfg = json!({"_class_name":"AutoencoderKLCogVideoX","act_fn":"silu","block_out_channels":[2,4],
 "down_block_types":["CogVideoXDownBlock3D","CogVideoXDownBlock3D"],"up_block_types":["CogVideoXUpBlock3D","CogVideoXUpBlock3D"],
 "latent_channels":2,"in_channels":3,"out_channels":3,"layers_per_block":1,"norm_num_groups":1,"norm_eps":1e-6,"force_upcast":true,
 "scaling_factor":1.1,"use_quant_conv":false,"use_post_quant_conv":false,"temporal_compression_ratio":2});
    write(&dir, "config.json", cfg.clone());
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

fn wan_weights(t: &mut TensorWriter<'_>, last: usize) {
    filter(t, "post_quant_conv", 2, 2, 1);
    filter(t, "decoder.conv_in", 2, 8, 3);
    let a = "decoder.mid_block.attentions.0";
    t(&format!("{a}.norm.gamma"), &[8, 1, 1]);
    for (name, out) in [("to_qkv", 24), ("proj", 8)] {
        t(&format!("{a}.{name}.weight"), &[out, 8, 1, 1]);
        t(&format!("{a}.{name}.bias"), &[out]);
    }
    for (prefix, i, o) in [
        ("mid_block", 8, 8),
        ("up_blocks.0", 8, 8),
        ("up_blocks.1", 4, 8),
        ("up_blocks.2", 4, 4),
    ] {
        for j in 0..2 {
            let n = format!("decoder.{prefix}.resnets.{j}");
            let input = if j == 0 { i } else { o };
            if input != o {
                filter(t, &format!("{n}.conv_shortcut"), input, o, 1);
            }
            for (l, c) in [(1, input), (2, o)] {
                t(&format!("{n}.norm{l}.gamma"), &[c, 1, 1, 1]);
                filter(t, &format!("{n}.conv{l}"), c, o, 3);
            }
        }
    }
    for i in 0..2 {
        let n = format!("decoder.up_blocks.{i}.upsamplers.0");
        t(&format!("{n}.time_conv.weight"), &[16, 8, 3, 1, 1]);
        t(
            &format!("{n}.time_conv.bias"),
            &[if i == 0 { 16 } else { last }],
        );
        t(&format!("{n}.resample.1.weight"), &[4, 8, 3, 3]);
        t(&format!("{n}.resample.1.bias"), &[4]);
    }
    t("decoder.norm_out.gamma", &[4, 1, 1, 1]);
    filter(t, "decoder.conv_out", 4, 3, 3);
}

#[test]
fn wan_causal_decoder_matches_bypassed_first_frame_and_learned_phases() -> Result<()> {
    let tmp = tempdir()?;
    let dir = tmp.path().join("vae");
    write(
        &dir,
        "config.json",
        json!({"_class_name":"AutoencoderKLWan","base_dim":4,"z_dim":2,"dim_mult":[1,2,2],"num_res_blocks":1,"temperal_downsample":[true,true],"attn_scales":[],"dropout":0.0,"latents_mean":[0.,0.],"latents_std":[1.,1.]}),
    );
    let save = |last| {
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            "F32",
            |k, n| {
                let mut a = distinct_weights(k, n);
                for v in &mut a {
                    if k.ends_with(".gamma") {
                        *v += 1.;
                    }
                    if k.ends_with(".weight") {
                        *v *= 0.25;
                    }
                }
                a
            },
            |t| wan_weights(t, last),
        )
    };
    save(16);
    let import = |t| {
        import_wan_decoder(
            &dir,
            [t, 2, 3],
            Limits::default(),
            WeightLimits::default(),
            nxrt_mobius::builder::Limits {
                max_nodes: 10000,
                max_inline_bytes: 1000000,
            },
            Arc::new(Admission),
        )
    };
    // Diffusers 0.44.0 AutoencoderKLWan.decode in FP32, pixel (3,4).
    for (t, expected) in [
        (1, &[-0.3031275f32][..]),
        (
            2,
            &[-0.3031243, -0.30560613, -0.2619203, -0.3260537, -0.2958491][..],
        ),
        (
            3,
            &[
                -0.30312747,
                -0.3056031,
                -0.26192737,
                -0.326053,
                -0.29585016,
                -0.3180656,
                -0.2967241,
                -0.3142668,
                -0.30282378,
            ][..],
        ),
    ] {
        let output = tempdir()?;
        let mut engine = package(output.path(), import(t)?.into_video_decoder()?)?;
        let req =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input(
                    "latent",
                    Tensor::from_slice_f32(&data(12 * t), &[1, 2, t as i64, 2, 3])?,
                );
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("video").unwrap();
        assert_eq!(y.shape(), &[1, 3, expected.len() as i64, 8, 12]);
        let pixels = y.to_vec_f32()?;
        for (i, v) in expected.iter().enumerate() {
            let actual = pixels[(expected.len() + i) * 96 + 40];
            assert!(
                (actual - v).abs() < 2e-5,
                "frame {i} of {t} latents: {actual} vs {v}"
            );
        }
    }
    save(15);
    assert!(
        import(1)
            .err()
            .unwrap()
            .to_string()
            .contains("time_conv.bias")
    );
    Ok(())
}
