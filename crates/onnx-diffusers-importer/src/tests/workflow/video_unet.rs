//! Diffusers 0fe91f03 eval, every state_dict entry (including PE buffers)
//! filled with distinct_weights. Exercise both projection types and mid paths.
use super::*;
use refiners::{TensorWriter, linear};

fn pair(t: &mut TensorWriter<'_>, n: &str, shape: &[usize]) {
    t(&format!("{n}.weight"), shape);
    t(&format!("{n}.bias"), &shape[..1]);
}
fn attention(t: &mut TensorWriter<'_>, n: &str, motion: bool, affine: bool) {
    pair(t, &format!("{n}.norm"), &[32]);
    for k in ["proj_in", "proj_out"] {
        pair(
            t,
            &format!("{n}.{k}"),
            if affine || motion {
                &[32, 32]
            } else {
                &[32, 32, 1, 1]
            },
        );
    }
    let b = format!("{n}.transformer_blocks.0");
    if motion {
        t(&format!("{b}.pos_embed.pe"), &[1, 5, 32]);
    }
    for j in 1..=3 {
        pair(t, &format!("{b}.norm{j}"), &[32]);
    }
    for j in 1..=2 {
        let a = format!("{b}.attn{j}");
        for k in ["q", "k", "v"] {
            let d = if !motion && j == 2 && k != "q" { 6 } else { 32 };
            t(&format!("{a}.to_{k}.weight"), &[32, d]);
        }
        linear(t, &format!("{a}.to_out.0"), 32, 32);
    }
    linear(t, &format!("{b}.ff.net.0.proj"), 32, 256);
    linear(t, &format!("{b}.ff.net.2"), 128, 32);
}
fn weights(t: &mut TensorWriter<'_>, affine: bool) {
    pair(t, "conv_in", &[32, 2, 3, 3]);
    pair(t, "conv_norm_out", &[32]);
    pair(t, "conv_out", &[2, 32, 3, 3]);
    linear(t, "time_embedding.linear_1", 32, 128);
    linear(t, "time_embedding.linear_2", 128, 128);
    for k in ["up", "down"] {
        pair(
            t,
            &format!("{k}_blocks.0.{k}samplers.0.conv"),
            &[32, 32, 3, 3],
        );
    }
    for (n, cross) in [
        ("down_blocks.0", true),
        ("down_blocks.1", false),
        ("mid_block", true),
        ("up_blocks.0", false),
        ("up_blocks.1", true),
    ] {
        let up = n.starts_with("up");
        let d = if up { 64 } else { 32 };
        for k in 0..if n.starts_with("down") { 1 } else { 2 } {
            let r = format!("{n}.resnets.{k}");
            pair(t, &format!("{r}.norm1"), &[d]);
            pair(t, &format!("{r}.norm2"), &[32]);
            pair(t, &format!("{r}.conv1"), &[32, d, 3, 3]);
            pair(t, &format!("{r}.conv2"), &[32, 32, 3, 3]);
            linear(t, &format!("{r}.time_emb_proj"), 128, 32);
            if up {
                pair(t, &format!("{r}.conv_shortcut"), &[32, 64, 1, 1]);
            }
            if n == "mid_block" && k == 1 {
                continue;
            }
            if cross {
                attention(t, &format!("{n}.attentions.{k}"), false, affine);
            }
            if n != "mid_block" || !affine {
                attention(t, &format!("{n}.motion_modules.{k}"), true, affine);
            }
        }
    }
}

#[test]
fn motion_prediction() -> Result<()> {
    let references: [&[f32]; 2] = [
        &[
            -0.017186, -0.103325, -0.30702, -0.635396, -0.790065, -1.041407, -0.985695, -0.91413,
            0.035967, -0.115628, -0.348767, -0.654049, -0.749445, -1.014511, -0.952949, -0.875016,
            -0.130181, -0.187523, -0.220112, -0.492174, -0.840687, -1.035611, -1.040209, -0.939933,
            0.116218, 0.358906, 0.27947, 0.108121, -0.001798, -0.091301, -0.294996, -0.610876,
            0.14591, 0.372657, 0.247306, 0.065516, 0.051356, -0.103604, -0.336743, -0.629528,
            0.096879, 0.284894, 0.271613, 0.172777, -0.114793, -0.175499, -0.208088, -0.467653,
        ],
        &[
            -0.045159, -0.101634, -0.278618, -0.609864, -0.788672, -1.025325, -0.995717, -0.945105,
            0.007659, -0.114008, -0.317023, -0.628057, -0.758455, -1.007708, -0.975237, -0.912969,
            -0.118707, -0.172977, -0.224448, -0.501989, -0.839855, -1.0317, -1.040405, -0.961173,
            0.097647, 0.349277, 0.296887, 0.129894, -0.029771, -0.08961, -0.266594, -0.585343,
            0.12451, 0.360826, 0.26848, 0.091052, 0.023047, -0.101984, -0.304999, -0.603536,
            0.080119, 0.290797, 0.290816, 0.17752, -0.103319, -0.160953, -0.212424, -0.477468,
            -0.01739, -0.122875, -0.306018, -0.601354, -0.779259, -1.019871, -0.982679, -0.922253,
            -0.068228, -0.134141, -0.264872, -0.566935, -0.817627, -1.021126, -1.001227, -0.947154,
            -0.017803, -0.108507, -0.297658, -0.623614, -0.772926, -1.016252, -0.982239, -0.927658,
            0.100445, 0.348422, 0.27362, 0.119207, -0.002002, -0.110851, -0.293995, -0.576833,
            0.086782, 0.321077, 0.288844, 0.150243, -0.052839, -0.122117, -0.252848, -0.542414,
            0.105218, 0.355453, 0.290531, 0.10931, -0.002415, -0.096483, -0.285634, -0.599093,
        ],
    ];
    for (case, expected) in references.into_iter().enumerate() {
        let affine = case == 1;
        let batch = case + 1;
        let b = batch as i64;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut config = json!({
            "_class_name": "UNetMotionModel",
            "_diffusers_version": "0.44.0.dev0",
            "act_fn": "silu",
            "addition_embed_type": null,
            "addition_time_embed_dim": null,
            "block_out_channels": [32, 32],
            "cross_attention_dim": 6,
            "down_block_types": ["CrossAttnDownBlockMotion", "DownBlockMotion"],
            "downsample_padding": 1,
            "encoder_hid_dim": null,
            "encoder_hid_dim_type": null,
            "in_channels": 2,
            "layers_per_block": 1,
            "mid_block_layers": 1,
            "mid_block_scale_factor": 1,
            "motion_max_seq_length": 5,
            "motion_num_attention_heads": 2,
            "norm_eps": 1e-05,
            "norm_num_groups": 32,
            "num_attention_heads": 4,
            "out_channels": 2,
            "projection_class_embeddings_input_dim": null,
            "reverse_motion_num_attention_heads": null,
            "reverse_temporal_transformer_layers_per_block": null,
            "reverse_transformer_layers_per_block": null,
            "sample_size": null,
            "temporal_transformer_layers_per_block": 1,
            "temporal_transformer_layers_per_mid_block": 1,
            "time_cond_proj_dim": null,
            "transformer_layers_per_block": 1,
            "transformer_layers_per_mid_block": null,
            "up_block_types": ["UpBlockMotion", "CrossAttnUpBlockMotion"],
            "use_linear_projection": false,
            "use_motion_mid_block": true
        });
        config["use_linear_projection"] = json!(affine);
        config["use_motion_mid_block"] = json!(!affine);
        write(&dir, "config.json", config.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            ["F16", "BF16"][case],
            distinct_weights,
            |t| weights(t, affine),
        );
        let build = |frames| {
            VideoUnet {
                frames,
                batch,
                tokens: 2,
                height: 2,
                width: 4,
            }
            .import_motion(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build(3)?;
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(48 * batch), &[b, 2, 3, 2, 4])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[12., 50.][..batch], &[b])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(36 * batch), &[3 * b, 2, 6])?,
        );
        let output = engine.run_pipeline_outputs(req)?;
        let y = output.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[b, 2, 3, 2, 4]);
        for (i, (a, e)) in y.to_vec_f32()?.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 5e-5, "{case} {i}: {a} vs {e}");
        }
        assert!(build(6).is_err());
        for (key, value) in [
            ("motion_num_attention_heads", 3),
            ("motion_max_seq_length", 4),
            ("temporal_transformer_layers_per_block", 2),
        ] {
            let mut bad = config.clone();
            bad[key] = json!(value);
            write(&dir, "config.json", bad);
            assert!(build(3).is_err(), "{key}");
        }
    }
    Ok(())
}
