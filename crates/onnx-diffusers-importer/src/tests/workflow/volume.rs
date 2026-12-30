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
