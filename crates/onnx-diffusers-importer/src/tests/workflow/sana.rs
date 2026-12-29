use super::{
    refiners::{TensorWriter, linear},
    *,
};

fn weights(t: &mut TensorWriter<'_>, guided: bool, video: bool) {
    let pt = if video && guided { 2 } else { 1 };
    if video {
        t("patch_embedding.weight", &[16, 2, pt, 2, 2]);
        t("patch_embedding.bias", &[16]);
    } else {
        t("patch_embed.proj.weight", &[16, 2, 2, 2]);
        t("patch_embed.proj.bias", &[16]);
    }
    let mut embed = |n: &str, i| {
        linear(t, &format!("{n}.linear_1"), i, 16);
        linear(t, &format!("{n}.linear_2"), 16, 16);
    };
    embed("caption_projection", 10);
    if guided {
        embed("time_embed.timestep_embedder", 256);
        embed("time_embed.guidance_embedder", 256);
    } else {
        embed("time_embed.emb.timestep_embedder", 256);
    }
    linear(t, "time_embed.linear", 16, 96);
    t("caption_norm.weight", &[16]);
    for i in 0..2 {
        let n = format!("transformer_blocks.{i}");
        t(&format!("{n}.scale_shift_table"), &[6, 16]);
        if video {
            t(&format!("{n}.ff.conv_temp.weight"), &[16, 16, 3, 1]);
        }
        for j in [1, 2] {
            if video && !guided {
                for key in ["norm_q", "norm_k"] {
                    t(&format!("{n}.attn{j}.{key}.weight"), &[16]);
                }
            }
            for k in ["to_q", "to_k", "to_v", "to_out.0"] {
                let key = format!("{n}.attn{j}.{k}");
                if j == 1 && !guided && k != "to_out.0" {
                    t(&format!("{key}.weight"), &[16, 16]);
                } else {
                    linear(t, &key, 16, 16);
                }
            }
        }
        for (key, shape) in [
            ("conv_inverted", [80, 16, 1, 1]),
            ("conv_depth", [80, 1, 3, 3]),
        ] {
            t(&format!("{n}.ff.{key}.weight"), &shape);
            t(&format!("{n}.ff.{key}.bias"), &[80]);
        }
        t(&format!("{n}.ff.conv_point.weight"), &[16, 40, 1, 1]);
    }
    t("scale_shift_table", &[2, 16]);
    linear(t, "proj_out", 16, 4 * pt);
}

#[test]
fn sana_matches_guided_and_plain_predictions() -> Result<()> {
    let mut comparisons = References::default();
    // Diffusers 0fe91f03 SanaTransformer2DModel.eval(), FP32, distinct_weights.
    for (batch, reference) in [
        (
            1,
            &[
                -0.1686408, 1.095458, -0.0285922, 0.9926887, -0.6952631, -0.7622914, -0.8233074,
                -0.8087257, 0.027841, 1.0328317, 0.0147417, 0.9975675, -0.7684652, -0.8048172,
                -0.7569652, -0.710083,
            ][..],
        ),
        (
            2,
            &[
                0.0347552, 0.2778932, 0.0802262, 0.3509412, -0.3543711, -1.3512172, -0.4458288,
                -1.5219843, 0.1833589, 0.0884099, 0.1383969, 0.140944, -0.1759146, -1.317103,
                -0.1522838, -1.4214659, 0.0651076, 0.0452702, -0.0614319, 0.1360716, -0.2800865,
                -1.1829994, -0.2167131, -1.3420272, 0.0344163, 0.2615116, 0.0238427, 0.4028457,
                -0.1984479, -1.2913934, -0.1656482, -1.5127898,
            ][..],
        ),
    ] {
        check(&mut comparisons, batch, false, reference)?;
    }
    comparisons.finish()
}

#[test]
fn sana_video_matches_rotated_predictions() -> Result<()> {
    let mut comparisons = References::default();
    // Diffusers 0fe91f03 SanaVideoTransformer3DModel.eval(), FP32.
    check(
        &mut comparisons,
        1,
        true,
        &[
            -0.8616582, 1.0148108, -1.0723995, 1.5804849, 1.0031145, -0.1609962, 1.3925803,
            0.0350444, -0.9951717, 1.365_071, -0.9843791, 1.7115405, 1.1039131, 0.237628,
            1.0736654, 0.0961159, -0.9697838, 1.5797551, -0.9039447, 1.3667762, 1.2197673,
            0.0029987, 1.2975948, -0.0279819, -1.058844, 1.7006011, -1.0436355, 1.8497338,
            1.1404386, 0.1860137, 1.0169885, 0.1145576,
        ],
    )?;
    check(
        &mut comparisons,
        2,
        true,
        &[
            -0.7447813, 1.5803971, -0.8649745, 1.647664, 1.3091896, 0.310177, 1.1723115, 0.4076535,
            -1.0355005, 1.397398, -0.7260531, 1.0650189, 0.9449203, 0.7762368, 1.2662208,
            0.1886392, -1.6642299, -1.5236611, -1.8365767, -1.5237268, -0.4029714, 0.6538656,
            -0.3927338, 0.7319444, -1.0633078, -1.0231197, -1.5537496, -1.0367358, -0.9683068,
            -0.0483135, -0.4710022, 0.1305092, -0.9175093, 0.9922692, -0.6196142, 1.1673063,
            1.6792865, 0.0696058, 1.6276113, 0.0617525, -0.8131858, 1.5873133, -0.9254384,
            1.657042, 0.8926097, 0.7265373, 0.7882589, 0.7962151, -1.3984874, -1.2647798,
            -1.2449591, -1.3979505, -0.5747792, -0.508687, -0.1568328, 0.1170781, -1.3603195,
            -1.1852632, -1.5991846, -1.2564833, -0.7456016, 0.4048691, -0.6741986, 0.5643703,
            -0.8090398, 1.2008387, -0.5941596, 1.193717, 1.6961422, 0.4138255, 1.6493882,
            0.0541068, -0.6667715, 1.4918668, -0.7617379, 1.6000664, 0.5672373, 0.8591641,
            0.7396126, 0.8795556, -1.1594031, -1.2655979, -1.2022951, -1.3459568, -0.481461,
            -0.3382799, -0.0870875, 0.0094967, -1.0744184, -0.9057617, -1.3867536, -1.0667993,
            -0.5641259, 0.0969427, -0.5676469, 0.2493865, -0.9556012, 1.4828818, -0.6020036,
            1.2066119, 1.1084254, 0.717173, 1.3319073, 0.2117499, -0.5371109, 0.9625211,
            -0.9512769, 1.3098332, 1.4765284, 0.2112013, 1.3373199, 0.4271273, -1.2898661,
            -1.1853442, -1.5073242, -1.1116585, -0.6110022, -0.0903166, -0.2357415, -0.163688,
            -0.990931, -1.2112988, -1.3721964, -1.4915652, -0.1532423, -0.0999222, -0.4239743,
            0.3455161,
        ],
    )?;
    comparisons.finish()
}

fn check(comparisons: &mut References, batch: usize, video: bool, reference: &[f32]) -> Result<()> {
    let guided = batch == 2;
    let root = tempdir()?;
    let dir = root.path().join("transformer");
    let mut cfg = json!({"_class_name":"SanaTransformer2DModel","sample_size":4,"patch_size":2,"in_channels":2,"out_channels":1,"num_layers":2,"num_attention_heads":2,"attention_head_dim":8,"num_cross_attention_heads":4,"cross_attention_head_dim":4,"cross_attention_dim":16,"caption_channels":10,"mlp_ratio":2.5,"guidance_embeds":guided,"attention_bias":guided,"interpolation_scale":guided.then_some(2),"norm_elementwise_affine":false,"norm_eps":1e-6});
    if video {
        cfg["_class_name"] = json!("SanaVideoTransformer3DModel");
        cfg["patch_size"] = json!([batch, 2, 2]);
        cfg["qk_norm"] = json!((!guided).then_some("rms_norm_across_heads"));
        cfg["rope_max_seq_len"] = json!(2);
        cfg["interpolation_scale"] = json!(null);
    }
    write(&dir, "config.json", cfg.clone());
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        |name, n| {
            let mut v = distinct_weights(name, n);
            if name.contains(".norm_") {
                for f in &mut v {
                    *f += 1.;
                }
            }
            v
        },
        |t| weights(t, guided, video),
    );
    let build = || {
        if video {
            return SanaVideo {
                batch,
                text_tokens: 3,
                extent: [batch * 2, 4, 4],
                patch_timesteps: !guided,
            }
            .import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            );
        }
        SanaImage {
            batch,
            text_tokens: 3,
        }
        .import(
            &dir,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    let model = build()?;
    let count = |name: &str| {
        model
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == name)
            .count()
    };
    assert_eq!(count("Attention"), 2);
    assert_eq!(count("MatMul"), if video { 6 } else { 4 });
    let mut engine = package(root.path(), model.into_transformer()?)?;
    let b = batch as i64;
    let mut req = PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![]),
        options: Default::default(),
    })
    .with_input(
        "sample",
        if video {
            Tensor::from_slice_f32(&values(64 * batch * batch), &[b, 2, 2 * b, 4, 4])?
        } else {
            Tensor::from_slice_f32(&values(batch * 32), &[b, 2, 4, 4])?
        },
    )
    .with_input(
        "encoder_hidden_states",
        Tensor::from_slice_f32(&values(batch * 30), &[b, 3, 10])?,
    )
    .with_input(
        "encoder_attention_mask",
        Tensor::from_slice_f32(&[1., 1., 1., 1., 0., 0.][..batch * 3], &[b, 3])?,
    )
    .with_input(
        "timestep",
        if video && !guided {
            Tensor::from_slice_f32(&[0., 0., 0., 0., 0.431, 0.431, 0.431, 0.431], &[1, 8])?
        } else {
            Tensor::from_slice_f32(&[0.431, 0.731][..batch], &[b])?
        },
    );
    if guided {
        req = req.with_input("guidance", Tensor::from_slice_f32(&[2., 3.], &[2])?);
    }
    let y = engine
        .run_pipeline_outputs(req)?
        .aggregate("noise_pred")
        .unwrap()
        .to_vec_f32()?;
    assert_eq!(y.len(), reference.len());
    comparisons.compare(&y, reference, 4e-5, format_args!("batch {batch}"));
    for (key, value) in [
        ("qk_norm", json!("rms_norm")),
        ("mlp_ratio", json!(3)),
        ("num_cross_attention_heads", json!(2)),
        ("patch_size", json!(0)),
        ("rope_max_seq_len", json!(1)),
        ("interpolation_scale", json!(-1)),
    ] {
        let mut changed = cfg.clone();
        changed[key] = value;
        write(&dir, "config.json", changed);
        assert!(build().is_err(), "{key}");
    }
    Ok(())
}
