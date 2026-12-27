use super::*;

fn checkpoint(global: bool) -> TempDir {
    let root = tempdir().unwrap();
    let mode = if global { "global" } else { "local" };
    write(
        root.path(),
        "transformer/config.json",
        json!({
        "_class_name":"LongCatAudioDiTTransformer","dit_dim":16,"dit_depth":2,"dit_heads":2,
        "dit_text_dim":10,"latent_dim":4,"dropout":0.0,"bias":true,"cross_attn":true,
        "adaln_type":mode,"adaln_use_text_cond":true,"long_skip":true,"text_conv":global,
        "qk_norm":true,"cross_attn_norm":!global,"eps":1e-6,"use_latent_condition":global,"ff_mult":2.0
        }),
    );
    named_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        "F32",
        weight_values,
        |tensor| {
            let mut pair = |n: &str, s: &[usize]| {
                tensor(&format!("{n}.weight"), s);
                tensor(&format!("{n}.bias"), &s[..1]);
            };
            for (key, input) in [
                ("time_embed.time_mlp", 256),
                ("input_embed.proj", 4),
                ("text_embed.proj", 10),
                ("latent_embed.proj", 4),
                ("latent_cond_embedder.proj", 32),
            ] {
                if !global && key.starts_with("latent") {
                    continue;
                }
                pair(&format!("{key}.0"), &[16, input]);
                pair(&format!("{key}.2"), &[16, 16]);
            }
            pair("norm_out.linear", &[32, 16]);
            pair("proj_out", &[4, 16]);
            if global {
                pair("adaln_global_mlp.mlp.1", &[96, 16]);
                for i in 0..4 {
                    let n = format!("text_conv_layer.{i}");
                    pair(&format!("{n}.dwconv"), &[16, 1, 7]);
                    pair(&format!("{n}.norm"), &[16]);
                    pair(&format!("{n}.pwconv1"), &[32, 16]);
                    pair(&format!("{n}.pwconv2"), &[16, 32]);
                }
            }
            for i in 0..2 {
                let n = format!("blocks.{i}");
                if !global {
                    pair(&format!("{n}.adaln_mlp.mlp.1"), &[96, 16]);
                    pair(&format!("{n}.cross_attn_norm"), &[16]);
                    pair(&format!("{n}.cross_attn_norm_c"), &[16]);
                }
                for a in ["self_attn", "cross_attn"] {
                    for k in ["to_q", "to_k", "to_v", "to_out.0"] {
                        pair(&format!("{n}.{a}.{k}"), &[16, 16]);
                    }
                }
                pair(&format!("{n}.ffn.ff.0"), &[32, 16]);
                pair(&format!("{n}.ffn.ff.3"), &[16, 32]);
            }
            if global {
                for i in 0..4 {
                    for k in ["gamma", "beta"] {
                        tensor(&format!("text_conv_layer.{i}.grn.{k}"), &[1, 1, 32]);
                    }
                }
            }
            for i in 0..2 {
                if global {
                    tensor(&format!("blocks.{i}.adaln_scale_shift"), &[96]);
                }
                for a in ["self_attn", "cross_attn"] {
                    for k in ["q", "k"] {
                        tensor(&format!("blocks.{i}.{a}.{k}_norm.weight"), &[16]);
                    }
                }
            }
        },
    );
    root
}

// Diffusers 0fe91f0 on CPU, two heads and two distinct blocks. The
// references were evaluated separately, then batched in Native. The local
// profile uses affine cross norms and the global profile fuses latent context.
#[test]
fn native_longcat_audio_masks_both_streams() -> Result<()> {
    for (global, expected) in [
        (
            true,
            [
                0.20896, 0.624555, -0.050088, -1.436619, 0.21091, 0.627307, -0.052318, -1.433525,
                0.212873, 0.630028, -0.054596, -1.430496, 0.214775, 0.63273, -0.056907, -1.427517,
                0.0, 0.0, -0.0, -0.0, -0.058885, 1.065743, -0.103114, -0.853139, -0.056357,
                1.069641, -0.105791, -0.850092, -0.053867, 1.073449, -0.108505, -0.847125, 0.0,
                0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0,
            ],
        ),
        (
            false,
            [
                0.603202, 0.777607, -1.073104, -0.950961, 0.592278, 0.759265, -1.074743, -0.964407,
                0.580528, 0.740195, -1.07204, -0.978947, 0.568037, 0.720559, -1.064876, -0.994587,
                0.0, 0.0, -0.0, -0.0, 0.327682, 0.660648, -0.53928, -0.656974, 0.319533, 0.626915,
                -0.537354, -0.651032, 0.31119, 0.592029, -0.53194, -0.646733, 0.0, 0.0, 0.0, -0.0,
                0.0, 0.0, 0.0, -0.0,
            ],
        ),
    ] {
        let root = checkpoint(global);
        let dir = root.path().join("transformer");
        let build = || {
            import_longcat_audio(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let mut engine = package(root.path(), build()?.into_transformer()?)?;
        for padding in [None, Some(100.)] {
            let mut text = values(30).repeat(2);
            let mut x = values(20).repeat(2);
            if let Some(p) = padding {
                text[20..30].fill(p);
                text[40..].fill(p);
                x[16..20].fill(p);
                x[32..].fill(p);
            }
            let mut req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input("sample", Tensor::from_slice_f32(&x, &[2, 5, 4])?)
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&text, &[2, 3, 10])?,
            )
            .with_input(
                "attention_mask",
                Tensor::from_slice_f32(&[1., 1., 1., 1., 0., 1., 1., 1., 0., 0.], &[2, 5])?,
            )
            .with_input(
                "encoder_attention_mask",
                Tensor::from_slice_f32(&[1., 1., 0., 1., 0., 0.], &[2, 3])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[0.43, 0.76], &[2])?);
            if global {
                req = req.with_input(
                    "latent_cond",
                    Tensor::from_slice_f32(&x.iter().map(|v| -v).collect::<Vec<_>>(), &[2, 5, 4])?,
                );
            }
            let actual = engine
                .run_pipeline_outputs(req)?
                .aggregate("velocity")
                .unwrap()
                .to_vec_f32()?;
            assert_eq!(actual.len(), expected.len());
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (a - b).abs() < 2e-5,
                    "global {global} index {i}: {a} vs {b}"
                );
            }
            assert_eq!(&actual[16..20], &[0.; 4]);
            assert_eq!(&actual[32..], &[0.; 8]);
        }
        let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
        for (key, bad) in [
            ("dit_heads", json!(3)),
            ("adaln_type", json!("unknown")),
            ("dit_text_dim", json!(11)),
            ("cross_attn", json!(false)),
        ] {
            let mut changed = cfg.clone();
            changed[key] = bad;
            write(&dir, "config.json", changed);
            assert!(build().is_err(), "{key}");
        }
    }
    Ok(())
}
