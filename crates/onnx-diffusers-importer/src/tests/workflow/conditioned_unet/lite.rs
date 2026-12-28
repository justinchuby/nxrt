//! Diffusers 0fe91f03 eval with distinct_weights for each state_dict tensor.
use super::*;

fn transformer(t: &mut TensorWriter<'_>, n: &str, c: usize, spatial: bool, kv: usize) {
    pair(t, &format!("{n}.norm"), &[c]);
    for key in ["proj_in", "proj_out"] {
        let path = format!("{n}.{key}");
        if kv == 1 {
            pair(t, &path, &[c, c, 1, 1]);
        } else {
            linear(t, &path, c, c);
        }
    }
    let b = format!("{n}.transformer_blocks.0");
    for j in 1..=3 {
        pair(t, &format!("{b}.norm{j}"), &[c]);
    }
    for j in 1..=2 {
        if j == 1 && !spatial {
            continue;
        }
        let a = format!("{b}.attn{j}");
        let d = if j == 1 { c } else { 8 };
        t(&format!("{a}.to_q.weight"), &[c, c]);
        for k in ["k", "v"] {
            t(&format!("{a}.to_{k}.weight"), &[kv * c / 4, d]);
        }
        for k in ["q", "k"] {
            t(&format!("{a}.norm_{k}.weight"), &[c / 4]);
        }
        linear(t, &format!("{a}.to_out.0"), c, c);
    }
    linear(t, &format!("{b}.ff.net.0.proj"), c, c * 6);
    linear(t, &format!("{b}.ff.net.2"), c * 3, c);
}
fn weights(t: &mut TensorWriter<'_>, kv: usize) {
    pair(t, "conv_in", &[8, 2, 3, 3]);
    pair(t, "conv_norm_out", &[8]);
    pair(t, "conv_out", &[2, 8, 3, 3]);
    linear(t, "encoder_hid_proj.0", 6, 8);
    t("encoder_hid_proj.1.weight", &[8]);
    for (key, d) in [("time_embedding", 8), ("add_embedding", 16)] {
        linear(t, &format!("{key}.linear_1"), d, 32);
        linear(t, &format!("{key}.linear_2"), 32, 32);
    }
    for (j, c) in [8, 16].into_iter().enumerate() {
        pair(
            t,
            &format!("down_blocks.{j}.downsamplers.0.conv"),
            &[c, c, 3, 3],
        );
        pair(
            t,
            &format!("up_blocks.{j}.upsamplers.0.conv"),
            &[16, 16, 3, 3],
        );
    }
    let mid = vec![16; kv + 1];
    for (n, inputs, c, spatial) in [
        ("down_blocks.0", &[8][..], 8, false),
        ("down_blocks.1", &[8], 16, false),
        ("down_blocks.2", &[16], 16, true),
        ("mid_block", &mid, 16, true),
        ("up_blocks.0", &[32, 32], 16, true),
        ("up_blocks.1", &[32, 24], 16, false),
        ("up_blocks.2", &[24, 16], 8, false),
    ] {
        for (i, &d) in inputs.iter().enumerate() {
            let r = format!("{n}.resnets.{i}");
            for (j, input, out) in [(1, d, 2 * c), (2, 2 * c, c)] {
                pair(t, &format!("{r}.norm{j}"), &[input]);
                t(&format!("{r}.conv{j}.depthwise.weight"), &[input, 1, 3, 3]);
                t(
                    &format!("{r}.conv{j}.pointwise.weight"),
                    &[out, input, 1, 1],
                );
            }
            linear(t, &format!("{r}.time_emb_proj"), 32, 2 * c);
            if d != c {
                pair(t, &format!("{r}.conv_shortcut"), &[c, d, 1, 1]);
            }
            if n != "up_blocks.2" && !(n == "mid_block" && i == kv) {
                transformer(t, &format!("{n}.attentions.{i}"), c, spatial, kv);
            }
        }
    }
}

#[test]
fn compact_grouped_attention() -> Result<()> {
    let references: [[f32; 32]; 2] = [
        [
            -0.123914, -0.154013, -0.139548, -0.185452, -0.187762, -0.163772, -0.119402, -0.161745,
            -0.135096, -0.047045, 0.016437, -0.080898, -0.171157, -0.15626, -0.117663, -0.209692,
            -0.341744, -0.418801, -0.429769, -0.413055, -0.288141, -0.291923, -0.31378, -0.326244,
            -0.277886, -0.260783, -0.274947, -0.258316, -0.284655, -0.238792, -0.231863, -0.221715,
        ],
        [
            -0.118767, -0.151919, -0.147408, -0.188917, -0.184851, -0.166556, -0.134142, -0.169595,
            -0.127628, -0.034461, 0.033561, -0.062752, -0.17061, -0.154555, -0.119128, -0.214478,
            -0.343369, -0.416667, -0.427795, -0.415312, -0.299446, -0.308387, -0.322795, -0.3354,
            -0.286159, -0.262376, -0.264628, -0.245911, -0.292411, -0.241888, -0.222148, -0.208186,
        ],
    ];
    for (case, expected) in references.into_iter().enumerate() {
        let kv = case + 1;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut config: Value = serde_json::from_str(
            r#"{
            "_class_name": "DreamLiteUNetModel",
            "act_fn": "silu",
            "addition_embed_type": "time",
            "addition_embed_type_num_heads": 64,
            "addition_time_embed_dim": 8,
            "attention_head_dim": 4,
            "attention_type": "default",
            "block_out_channels": [8, 16, 16],
            "center_input_sample": false,
            "class_embeddings_concat": false,
            "conv_in_kernel": 3,
            "conv_out_kernel": 3,
            "cross_attention_dim": 8,
            "down_block_types": ["DreamLiteCrossAttnNoSelfAttnDownBlock2D", "DreamLiteCrossAttnNoSelfAttnDownBlock2D", "DreamLiteCrossAttnDownBlock2D"],
            "downsample_padding": 1,
            "dropout": 0.0,
            "dual_cross_attention": false,
            "encoder_hid_dim": 6,
            "encoder_hid_dim_type": "text_proj_rms",
            "ff_mult": 3,
            "flip_sin_to_cos": true,
            "freq_shift": 0,
            "in_channels": 2,
            "layers_per_block": 1,
            "mid_block_scale_factor": 1,
            "mid_block_type": "DreamLiteUNetMidBlock2DCrossAttn",
            "norm_eps": 1e-05,
            "norm_num_groups": 4,
            "num_kv_heads": 1,
            "num_mid_layers": 1,
            "only_cross_attention": false,
            "out_channels": 2,
            "projection_class_embeddings_input_dim": 16,
            "qk_norm": "rms_norm",
            "resnet_out_scale_factor": 1.0,
            "resnet_skip_time_act": false,
            "resnet_time_scale_shift": "default",
            "time_embedding_type": "positional",
            "transformer_layers_per_block": 1,
            "up_block_types": ["DreamLiteCrossAttnUpBlock2D", "DreamLiteCrossAttnNoSelfAttnUpBlock2D", "DreamLiteUpBlock2D"],
            "upcast_attention": false,
            "use_linear_projection": false,
            "use_sep_conv": true
        }"#,
        )?;
        config["num_mid_layers"] = json!(kv);
        config["num_kv_heads"] = json!(kv);
        config["use_linear_projection"] = json!(case == 1);
        write(&dir, "config.json", config.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            ["F16", "BF16"][case],
            distinct_weights,
            |t| weights(t, kv),
        );
        let build = || {
            DreamLite {
                batch: 1,
                height: 4,
                width: 4,
                tokens: 3,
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
        let mut count = 0;
        for n in graph
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Attention")
        {
            count += 1;
            assert_eq!(n.attr("q_num_heads").unwrap().as_int(), Some(4));
            assert_eq!(n.attr("kv_num_heads").unwrap().as_int(), Some(kv as i64));
        }
        assert_eq!(count, 10 + 2 * kv);
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(32), &[1, 2, 4, 4])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[12.], &[1])?)
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(18), &[1, 3, 6])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(&[1., 0., 1.], &[1, 3])?,
        )
        .with_input("time_ids", Tensor::from_slice_f32(&[4., 8.], &[1, 2])?);
        let output = engine.run_pipeline_outputs(req)?;
        let y = output.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[1, 2, 4, 4]);
        for (i, (a, e)) in y.to_vec_f32()?.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 5e-5, "{case} {i}: {a} vs {e}");
        }
        for (key, value) in [
            ("num_kv_heads", json!(3)),
            ("ff_mult", json!(2)),
            ("use_sep_conv", json!(false)),
            ("qk_norm", json!("layer_norm")),
            ("num_mid_layers", json!(0)),
        ] {
            let mut bad = config.clone();
            bad[key] = value;
            write(&dir, "config.json", bad);
            assert!(build().is_err(), "{key}");
        }
    }
    Ok(())
}
