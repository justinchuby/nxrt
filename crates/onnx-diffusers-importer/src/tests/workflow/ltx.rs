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
        let mut cfg = config();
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
                fixture,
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

fn config() -> serde_json::Value {
    json!({"_class_name":"LTXVideoTransformer3DModel","in_channels":4,"out_channels":3,"num_layers":2,"num_attention_heads":2,"attention_head_dim":8,"cross_attention_dim":16,"caption_channels":10,"activation_fn":"gelu-approximate","norm_elementwise_affine":false,"norm_eps":1e-6,"qk_norm":"rms_norm_across_heads","attention_bias":true,"attention_out_bias":true,"patch_size":1,"patch_size_t":1})
}
fn fixture(n: &str, len: usize) -> Vec<f32> {
    let mut v = distinct_weights(n, len);
    if n.contains("norm_") {
        v.iter_mut().for_each(|f| *f += 1.);
    }
    if n.contains("timestep_embedder.linear_1") {
        v.iter_mut().for_each(|f| *f *= 0.25);
    }
    v
}

fn joint_weights(t: &mut TensorWriter<'_>) {
    weights(t, false);
    linear(t, "audio_proj_in", 3, 12);
    linear(t, "audio_proj_out", 12, 2);
    t("audio_scale_shift_table", &[2, 12]);
    linear(t, "audio_caption_projection.linear_1", 10, 12);
    linear(t, "audio_caption_projection.linear_2", 12, 12);
    for (key, d, count) in [
        ("audio_time_embed", 12, 6),
        ("av_cross_attn_video_scale_shift", 16, 4),
        ("av_cross_attn_audio_scale_shift", 12, 4),
        ("av_cross_attn_video_a2v_gate", 16, 1),
        ("av_cross_attn_audio_v2a_gate", 12, 1),
    ] {
        linear(t, &format!("{key}.emb.timestep_embedder.linear_1"), 256, d);
        linear(t, &format!("{key}.emb.timestep_embedder.linear_2"), d, d);
        linear(t, &format!("{key}.linear"), d, count * d);
    }
    for i in 0..2 {
        let n = format!("transformer_blocks.{i}");
        t(&format!("{n}.audio_scale_shift_table"), &[6, 12]);
        t(
            &format!("{n}.video_a2v_cross_attn_scale_shift_table"),
            &[5, 16],
        );
        t(
            &format!("{n}.audio_a2v_cross_attn_scale_shift_table"),
            &[5, 12],
        );
        for (name, q, k) in [
            ("audio_attn1", 12, 12),
            ("audio_attn2", 12, 12),
            ("audio_to_video_attn", 16, 12),
            ("video_to_audio_attn", 12, 16),
        ] {
            let key = format!("{n}.{name}");
            for suffix in ["norm_q", "norm_k"] {
                t(&format!("{key}.{suffix}.weight"), &[12]);
            }
            linear(t, &format!("{key}.to_q"), q, 12);
            linear(t, &format!("{key}.to_k"), k, 12);
            linear(t, &format!("{key}.to_v"), k, 12);
            linear(t, &format!("{key}.to_out.0"), 12, q);
        }
        linear(t, &format!("{n}.audio_ff.net.0.proj"), 12, 48);
        linear(t, &format!("{n}.audio_ff.net.2"), 48, 12);
    }
}

#[test]
fn ltx2_exchanges_both_modalities_before_updating_either() -> Result<()> {
    let root = tempdir()?;
    let dir = root.path().join("transformer");
    let mut cfg = config();
    cfg.as_object_mut().unwrap().extend(json!({"_class_name":"LTX2VideoTransformer3DModel","audio_in_channels":3,"audio_out_channels":2,"audio_num_attention_heads":3,"audio_attention_head_dim":4,"audio_cross_attention_dim":12,"audio_pos_embed_max_pos":12,"cross_attn_timestep_scale_multiplier":500}).as_object().unwrap().clone());
    write(&dir, "config.json", cfg.clone());
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        fixture,
        |t| joint_weights(t),
    );
    let build = || {
        LtxVideo {
            model: LtxModel::AudioVideo {
                audio_tokens: 3,
                audio_text_tokens: 2,
            },
            batch: 1,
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
    assert_eq!(
        model
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Attention")
            .count(),
        12
    );
    // Four coordinate banks plus two timestep banks and two scaled gates.
    // The exchange projections reuse the stream timestep features.
    assert_eq!(
        model
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Cos")
            .count(),
        8
    );
    let mut engine = package(root.path(), model.into_transformer()?)?;
    // Diffusers 0fe91f03, FP32 eval. Perturb one stream at a time.
    for (dv, da, video, audio) in [
        (
            0.,
            0.,
            [
                -0.5393869, 1.5612426, -0.627761, -0.5946666, 1.5906295, -0.6585108, -0.6343652,
                1.6113975, -0.6685801, -0.6383003, 1.6152414, -0.6655306,
            ],
            [
                -0.0047624, 0.357102, -0.0156239, 0.2873519, -0.0303877, 0.2195523,
            ],
        ),
        (
            0.25,
            0.,
            [
                -0.6289178, 1.5828253, -0.7072016, -0.6705418, 1.5959598, -0.6980671, -0.6964641,
                1.5981975, -0.6853628, -0.6852281, 1.5722553, -0.6772453,
            ],
            [
                -0.0098726, 0.3869629, -0.0215901, 0.3123513, -0.0376958, 0.2399392,
            ],
        ),
        (
            0.,
            0.25,
            [
                -0.5769594, 1.5722404, -0.5554067, -0.6326696, 1.6087874, -0.5947256, -0.6726392,
                1.634503, -0.6131833, -0.673869, 1.6402408, -0.6180893,
            ],
            [
                -0.0158533, 0.2125489, -0.0133811, 0.1295502, -0.0156197, 0.0591322,
            ],
        ),
    ] {
        let shift = |n, delta: f32| values(n).into_iter().map(|x| x + delta).collect::<Vec<_>>();
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&shift(16, dv), &[1, 4, 4])?,
        )
        .with_input(
            "audio_sample",
            Tensor::from_slice_f32(&shift(9, da), &[1, 3, 3])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[0., 0.431, 0.731, 0.2], &[1, 4])?,
        )
        .with_input(
            "audio_timestep",
            Tensor::from_slice_f32(&[0.3, 0.1, 0.6], &[1, 3])?,
        )
        .with_input(
            "video_coords",
            Tensor::from_slice_f32(
                &[0., 0., 0.5, 0.5, 0., 32., 0., 32., 32., 0., 64., 32.],
                &[1, 3, 4],
            )?,
        )
        .with_input(
            "audio_coords",
            Tensor::from_slice_f32(&[0.1, 0.2, 0.3], &[1, 1, 3])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
        )
        .with_input(
            "audio_encoder_hidden_states",
            Tensor::from_slice_f32(&values(20), &[1, 2, 10])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(&[1., 1., 0.], &[1, 3])?,
        )
        .with_input(
            "audio_encoder_attention_mask",
            Tensor::from_slice_f32(&[1., 0.], &[1, 2])?,
        );
        let result = engine.run_pipeline_outputs(req)?;
        for (key, reference) in [("noise_pred", &video[..]), ("audio_noise_pred", &audio[..])] {
            let y = result.aggregate(key).unwrap().to_vec_f32()?;
            assert_eq!(y.len(), reference.len());
            for (i, (a, b)) in y.iter().zip(reference).enumerate() {
                assert!((a - b).abs() < 3e-5, "{key} {i}: {a} vs {b}");
            }
        }
    }
    for (key, value) in [
        ("audio_num_attention_heads", json!(2)),
        ("audio_gated_attn", json!(true)),
        ("timestep_scale_multiplier", json!(0)),
        ("audio_pos_embed_max_pos", json!(0)),
    ] {
        let mut bad = cfg.clone();
        bad[key] = value;
        write(&dir, "config.json", bad);
        assert!(build().is_err(), "{key}");
    }
    Ok(())
}
