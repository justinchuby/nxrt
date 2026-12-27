use super::{
    refiners::{TensorWriter, linear},
    *,
};

fn weights(t: &mut TensorWriter<'_>, refiner: bool) {
    linear(t, "proj_in", 4, 16);
    linear(t, "proj_out", 16, 3);
    t("scale_shift_table", &[2, 16]);
    for (n, i) in [
        ("caption_projection", 10),
        ("time_embed.emb.timestep_embedder", 256),
    ] {
        linear(t, &format!("{n}.linear_1"), i, 16);
        linear(t, &format!("{n}.linear_2"), 16, 16);
    }
    linear(t, "time_embed.linear", 16, 96);
    if refiner {
        linear(t, "audio_proj_in", 4, 16);
    }
    for i in 0..2 {
        let n = format!("transformer_blocks.{i}");
        t(&format!("{n}.scale_shift_table"), &[6, 16]);
        if refiner {
            t(
                &format!("{n}.video_a2v_cross_attn_scale_shift_table"),
                &[5, 16],
            );
        }
        for j in [1, 2] {
            for k in ["to_q", "to_k", "to_v", "to_out.0"] {
                linear(t, &format!("{n}.attn{j}.{k}"), 16, 16);
            }
            for k in ["norm_q", "norm_k"] {
                t(&format!("{n}.attn{j}.{k}.weight"), &[16]);
            }
        }
        linear(t, &format!("{n}.ff.net.0.proj"), 16, 64);
        linear(t, &format!("{n}.ff.net.2"), 64, 16);
    }
}

#[test]
fn packed_video_matches_ltx_and_sana_refiner() -> Result<()> {
    // Diffusers 0fe91f03, eval FP32. For the refiner feed the patch centers
    // to its interleaved RoPE helper and pass the resulting phases to forward.
    for (kind, batch, reference) in [
        (
            LtxModel::Video,
            1,
            &[
                -0.5042915, 1.5686873, -0.6446306, -0.5634381, 1.596_919, -0.6749817, -0.6098496,
                1.617548, -0.6725126, -0.6138175, 1.622306, -0.664155,
            ][..],
        ),
        (
            LtxModel::SanaWmRefiner,
            2,
            &[
                -0.5043399, 1.5685407, -0.6446584, -0.5635054, 1.5967767, -0.6750095, -0.6099258,
                1.61746, -0.6725135, -0.6138783, 1.6222963, -0.6641283, -0.6248077, 1.6730976,
                -0.5824451, -0.5472696, 1.5977172, -0.6298898, -0.5863393, 1.6279571, -0.6569324,
                -0.5876009, 1.6459616, -0.6510785,
            ][..],
        ),
    ] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let refiner = kind == LtxModel::SanaWmRefiner;
        let mut cfg = json!({"_class_name":"LTXVideoTransformer3DModel","in_channels":4,"out_channels":3,"num_layers":2,"num_attention_heads":2,"attention_head_dim":8,"cross_attention_dim":16,"caption_channels":10,"activation_fn":"gelu-approximate","norm_elementwise_affine":false,"norm_eps":1e-6,"qk_norm":"rms_norm_across_heads","attention_bias":true,"attention_out_bias":true,"patch_size":1,"patch_size_t":1});
        if refiner {
            cfg["_class_name"] = json!("SanaWMLTX2RefinerTransformer3DModel");
            cfg["rope_type"] = json!("interleaved");
            cfg["audio_in_channels"] = json!(4);
        }
        write(&dir, "config.json", cfg.clone());
        let save = |extra: bool| {
            named_weights(
                &dir.join("diffusion_pytorch_model.safetensors"),
                "F32",
                |n, len| {
                    let mut v = distinct_weights(n, len);
                    if n.contains("norm_") {
                        v.iter_mut().for_each(|f| *f += 1.);
                    }
                    if n.contains("timestep_embedder.linear_1") {
                        v.iter_mut().for_each(|f| *f *= 0.25);
                    }
                    v
                },
                |t| {
                    weights(t, refiner);
                    if extra {
                        t("transformer_blocks.0.audio_unknown.weight", &[1]);
                    }
                },
            )
        };
        save(false);
        let build = || {
            LtxVideo {
                model: kind,
                batch,
                video_tokens: 4,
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
        let count = |op: &str| {
            model
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == op)
                .count()
        };
        assert_eq!(count("Attention"), 4);
        assert_eq!(count("RotaryEmbedding"), 4);
        assert_eq!(count("Cos"), 2);
        let mut engine = package(root.path(), model.into_transformer()?)?;
        let b = batch as i64;
        let coords = [
            0., 0., 0.5, 0.5, 0., 32., 0., 32., 32., 0., 64., 32., 1., 1., 2., 2., 32., 0., 32.,
            0., 0., 32., 64., 96.,
        ];
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(16 * batch), &[b, 4, 4])?,
        )
        .with_input(
            "video_coords",
            Tensor::from_slice_f32(&coords[..12 * batch], &[b, 3, 4])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(
                &[0., 0.431, 0.731, 0.2, 0.15, 0.57, 0.72, 0.][..4 * batch],
                &[b, 4],
            )?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(30 * batch), &[b, 3, 10])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(&[1., 1., 0., 1., 0., 0.][..3 * batch], &[b, 3])?,
        );
        let y = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(y.len(), reference.len());
        for (i, (a, b)) in y.iter().zip(reference).enumerate() {
            assert!((a - b).abs() < 3e-5, "batch {batch}, {i}: {a} vs {b}");
        }
        drop(engine);
        for (key, val) in [
            ("rope_type", json!("split")),
            ("cross_attn_mod", json!(true)),
            ("cross_attention_dim", json!(8)),
            ("num_layers", json!(0)),
            ("base_height", json!(0)),
        ] {
            let mut bad = cfg.clone();
            bad[key] = val;
            write(&dir, "config.json", bad);
            assert!(build().is_err(), "{key}");
        }
        write(&dir, "config.json", cfg);
        save(true);
        assert!(build().is_err());
    }
    Ok(())
}
