use super::*;
use refiners::{TensorWriter, linear};

fn weights(t: &mut TensorWriter<'_>, case: usize) {
    let sound = case > 0;
    let action = case >= 2;
    t("embed_tokens.weight", &[16, 16]);
    t("lm_head.weight", &[16, 16]);
    for n in ["norm", "norm_moe_gen"] {
        t(&format!("{n}.weight"), &[16]);
    }
    linear(t, "proj_in", 8, 16);
    linear(t, "proj_out", 16, 8);
    linear(t, "time_embedder.linear_1", 256, 16);
    linear(t, "time_embedder.linear_2", 16, 16);
    if sound {
        t("audio_modality_embed", &[16]);
        linear(t, "audio_proj_in", 4, 16);
        linear(t, "audio_proj_out", 16, 4);
    }
    if action {
        t("action_modality_embed", &[16]);
        for (dir, width) in [("in", 16), ("out", 3)] {
            t(&format!("action_proj_{dir}.fc.weight"), &[3, 48]);
            t(&format!("action_proj_{dir}.bias.weight"), &[3, width]);
        }
    }
    for i in 0..2 {
        let n = format!("layers.{i}");
        for suffix in ["", "_moe_gen"] {
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                t(&format!("{n}.{norm}{suffix}.weight"), &[16]);
            }
            let m = format!("{n}.mlp{suffix}");
            if case == 0 {
                t(&format!("{m}.gate_proj.weight"), &[24, 16]);
            }
            t(&format!("{m}.up_proj.weight"), &[24, 16]);
            t(&format!("{m}.down_proj.weight"), &[16, 24]);
        }
        for key in [
            "to_q",
            "to_k",
            "to_v",
            "to_out",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_add_out",
        ] {
            let width = if key.contains("_k") || key.contains("_v") {
                8
            } else {
                16
            };
            let stem = format!("{n}.self_attn.{key}");
            if action {
                linear(t, &stem, 16, width);
            } else {
                t(&format!("{stem}.weight"), &[width, 16]);
            }
        }
        for k in ["norm_added_q", "norm_added_k"] {
            t(&format!("{n}.self_attn.{k}.weight"), &[8]);
        }
        if action {
            t(&format!("{n}.self_attn.k_norm_und_for_gen.weight"), &[8]);
        } else {
            for k in ["q", "k"] {
                t(&format!("{n}.self_attn.norm_{k}.weight"), &[8]);
            }
        }
    }
}

// Diffusers 0fe91f03 CPU. Contiguous packed spans. The final fixture
// selects action domain 1 and pads an odd-width video.
#[test]
fn causal_text_and_joint_generation() -> Result<()> {
    let references: [&[f32]; 9] = [
        &[
            -0.221611, -0.041088, -0.204776, -0.041865, -0.333443, -0.22821, -0.361123, -0.204405,
            -0.215255, -0.000249, -0.227045, 0.000402, -0.384904, -0.166577, -0.369267, -0.147726,
            -0.063838, -0.07787, -0.067271, -0.093999, -0.22266, -0.268501, -0.249, -0.247648,
            -0.068302, -0.024325, -0.061798, -0.023443, -0.299192, -0.306532, -0.313339, -0.302899,
        ],
        &[
            -0.223554, -0.041463, -0.207264, -0.042397, -0.328684, -0.233209, -0.355747, -0.21089,
            -0.218215, 0.000298, -0.229777, 0.000832, -0.385388, -0.163843, -0.368809, -0.144334,
            -0.069615, -0.073311, -0.074262, -0.089624, -0.226996, -0.269817, -0.253621, -0.248252,
            -0.069129, -0.017391, -0.062656, -0.016826, -0.308634, -0.305899, -0.323193, -0.302296,
        ],
        &[
            -0.195412, -0.195242, -0.187927, -0.228763, -0.227603, -0.233352, -0.159931, -0.145437,
            -0.107594, -0.238343, -0.22518, -0.161376,
        ],
        &[
            -0.18351, -0.054478, -0.20338, -0.247248, -0.312948, -0.226347, -0.176919, -0.062083,
            -0.181697, -0.237924, -0.305489, -0.251149, -0.241157, -0.007209, -0.245371, -0.144177,
            -0.322553, -0.141221, -0.277663, 0.000955, -0.261596, -0.143251, -0.300696, -0.146798,
        ],
        &[
            -0.068528, -0.066124, -0.061897, -0.35526, -0.3591, -0.367659, -0.171726, -0.167887,
            -0.161905, -0.178293, -0.168128, -0.135951,
        ],
        &[
            -0.162518, -0.173878, -0.137847, -0.161575, -0.173339, -0.123097,
        ],
        &[
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.177021, -0.061187, -0.181765, -0.240615, -0.30521,
            -0.254093, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.276967, 0.000908, -0.260395, -0.141886,
            -0.30248, -0.145651,
        ],
        &[
            -0.068835, -0.066395, -0.062075, -0.355764, -0.35967, -0.368327, -0.171067, -0.167165,
            -0.161092, -0.178721, -0.16852, -0.136181,
        ],
        &[
            -0.17146, -0.092746, -0.116046, -0.155353, -0.096258, -0.127102,
        ],
    ];
    for case in 0..4 {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let sound = case > 0;
        let action = case >= 2;
        let width = if action { 3 } else { 4 };
        let cfg = json!({"_class_name":"Cosmos3OmniTransformer","hidden_size":16,"head_dim":8,"intermediate_size":24,"latent_channel":2,"latent_patch_size":2,"patch_latent_dim":8,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"rope_axes_dim":[2,1,1],"rope_theta":10000.,"vocab_size":16,"sound_gen":sound,"sound_dim":4,"action_gen":action,"action_dim":3,"num_embodiment_domains":3,"attention_bias":action,"rms_norm_eps":1e-6,"qk_norm_for_text":!action,"use_und_k_norm_for_gen":sound,"hidden_act":if sound{"relu2"}else{"silu"},"timestep_scale":0.001});
        write(&dir, "config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            ["F32", "F16", "BF16", "F32"][case],
            distinct_weights,
            |t| weights(t, case),
        );
        let build = |sound: bool, domain: Option<usize>| {
            Cosmos3 {
                text_tokens: 3,
                extent: [2, 2, width],
                condition_frames: if case == 3 { vec![0] } else { vec![] },
                sound_tokens: sound.then_some(3),
                action: domain.map(|domain| ActionSequence { domain, tokens: 2 }),
            }
            .import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build(sound, action.then_some(if case == 3 { 2 } else { 1 }))?;
        assert_eq!(
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Attention")
                .count(),
            3
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let len = [7, 10, 12, 12][case];
        let pos = [
            [0, 1, 2, 10, 10, 11, 11, 20, 21, 22, 30, 31],
            [0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 2, 0, 1, 0, 1, 0, 0, 0, 0, 0],
        ];
        let ids = pos
            .iter()
            .flat_map(|v| v[..len].iter().copied())
            .collect::<Vec<i64>>();
        let times = [125., 125., 750., 750., 50., 250., 1000., 50., 750.];
        let times = &times[if case == 3 { 2 } else { 0 }..len - 3];
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input("input_ids", Tensor::from_slice_i64(&[5, 1, 7], &[3])?)
        .with_input(
            "position_ids",
            Tensor::from_slice_i64(&ids, &[3, len as i64])?,
        )
        .with_input(
            "vision_tokens",
            Tensor::from_slice_f32(&values(8 * width), &[1, 2, 2, 2, width as i64])?,
        )
        .with_input(
            "timesteps",
            Tensor::from_slice_f32(times, &[times.len() as i64])?,
        );
        if sound {
            req = req.with_input(
                "sound_tokens",
                Tensor::from_slice_f32(&values(12), &[4, 3])?,
            );
        }
        if action {
            req = req.with_input(
                "action_tokens",
                Tensor::from_slice_f32(&values(6), &[2, 3])?,
            );
        }
        let result = engine.run_pipeline_outputs(req)?;
        for (j, key) in ["noise_pred", "audio_noise_pred", "action_noise_pred"]
            .into_iter()
            .enumerate()
        {
            if j > case {
                assert!(result.aggregate(key).is_none());
                continue;
            }
            let y = result.aggregate(key).unwrap();
            let shape: &[i64] = match j {
                0 => &[1, 2, 2, 2, width as i64],
                1 => &[4, 3],
                _ => &[2, 3],
            };
            assert_eq!(y.shape(), shape);
            let expected = references[[0, 1, 3, 6][case] + j];
            let actual = y.to_vec_f32()?;
            assert_eq!(actual.len(), expected.len());
            for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
                assert!((a - e).abs() < 5e-5, "{case} {key} {i}: {a} vs {e}");
            }
        }
        assert!(build(false, None).is_ok());
        assert!(build(sound, Some(3)).is_err());
        for (key, v) in [
            ("rope_axes_dim", json!([1, 1, 1])),
            ("num_key_value_heads", json!(3)),
            ("intermediate_size", json!(12)),
            ("patch_latent_dim", json!(9)),
        ] {
            let mut bad = cfg.clone();
            bad[key] = v;
            write(&dir, "config.json", bad);
            assert!(
                build(sound, action.then_some(if case == 3 { 2 } else { 1 })).is_err(),
                "{key}"
            );
        }
    }
    Ok(())
}
