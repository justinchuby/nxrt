use super::*;

// Diffusers 0fe91f0 CPU, T/H/W/L Cartesian coordinates, two blocks of each kind.
#[test]
fn native_flux2_shared_modulation_and_packed_gate() -> Result<()> {
    for (guided, dtype, reference) in [
        (
            false,
            "F32",
            [
                -0.9434605, 0.4363799, -0.5503719, -0.3883959, -1.0021203, 0.5608698, -0.4794867,
                -0.7655781, 0.3792668, 0.0783866, 0.4142541, -0.3330259, 1.0344279, -0.320588,
                0.4563006, 0.6550633, 0.601207, -0.8023431, -0.0637628, 0.9171755, -0.9528522,
                0.4392431, -0.5617522, -0.4100916,
            ],
        ),
        (
            true,
            "BF16",
            [
                -0.9832872, 0.2607404, -0.6916651, -0.5558769, -1.0376503, 0.2150917, -0.7532021,
                -0.8584985, 0.0174077, -1.0337462, -1.262231, 0.4481951, 0.733942, -0.8088032,
                -0.0947078, 0.3323494, 0.2944628, -1.1093282, -0.5329351, 0.6822739, -0.9958084,
                0.2383198, -0.7216959, -0.5858337,
            ],
        ),
    ] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({
            "_class_name":"Flux2Transformer2DModel","patch_size":1,"in_channels":4,"out_channels":4,
            "num_layers":2,"num_single_layers":2,"attention_head_dim":10,"num_attention_heads":2,
            "joint_attention_dim":6,"timestep_guidance_channels":16,"mlp_ratio":1.5,
            "axes_dims_rope":[2,4,2,2],"rope_theta":2000,"eps":1e-6,"guidance_embeds":guided
        });
        write(root.path(), "transformer/config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            dtype,
            distinct_weights,
            |tensor| {
                let mut weight = |n: &str, shape: &[usize]| tensor(&format!("{n}.weight"), shape);
                for key in ["timestep", "guidance"] {
                    if key == "guidance" && !guided {
                        continue;
                    }
                    let stem = format!("time_guidance_embed.{key}_embedder");
                    weight(&format!("{stem}.linear_1"), &[20, 16]);
                    weight(&format!("{stem}.linear_2"), &[20, 20]);
                }
                for key in ["txt", "img"] {
                    weight(
                        &format!("double_stream_modulation_{key}.linear"),
                        &[120, 20],
                    );
                }
                weight("single_stream_modulation.linear", &[60, 20]);
                weight("x_embedder", &[20, 4]);
                weight("context_embedder", &[20, 6]);
                for i in 0..2 {
                    let n = format!("transformer_blocks.{i}");
                    for key in [
                        "to_q",
                        "to_k",
                        "to_v",
                        "to_out.0",
                        "add_q_proj",
                        "add_k_proj",
                        "add_v_proj",
                        "to_add_out",
                    ] {
                        weight(&format!("{n}.attn.{key}"), &[20, 20]);
                    }
                    for key in ["ff", "ff_context"] {
                        weight(&format!("{n}.{key}.linear_in"), &[60, 20]);
                        weight(&format!("{n}.{key}.linear_out"), &[20, 30]);
                    }
                    for key in ["attn.norm", "attn.norm_added"] {
                        for suffix in ["q", "k"] {
                            weight(&format!("{n}.{key}_{suffix}"), &[10]);
                        }
                    }
                    let a = format!("single_{n}.attn");
                    weight(&format!("{a}.to_qkv_mlp_proj"), &[120, 20]);
                    weight(&format!("{a}.to_out"), &[20, 50]);
                    for k in ["q", "k"] {
                        weight(&format!("{a}.norm_{k}"), &[10]);
                    }
                }
                weight("norm_out.linear", &[40, 20]);
                weight("proj_out", &[4, 20]);
            },
        );
        let build = || {
            import_flux2(
                &dir,
                FlowGeometry {
                    batch: 1,
                    text_tokens: 3,
                    rows: 2,
                    columns: 3,
                },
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
        // Three shared modulations and one packed input projection per single block.
        assert_eq!(count("Gemm"), if guided { 39 } else { 37 });
        let mut engine = package(root.path(), model.into_transformer()?)?;
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input("sample", Tensor::from_slice_f32(&values(24), &[1, 6, 4])?)
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(18), &[1, 3, 6])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[0.431], &[1])?);
        if guided {
            req = req.with_input("guidance", Tensor::from_slice_f32(&[3.5], &[1])?);
        }
        let y = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(y.len(), reference.len());
        for (i, (a, b)) in y.iter().zip(reference).enumerate() {
            assert!((a - b).abs() < 3e-5, "{dtype} index {i}: {a} vs {b}");
        }
        for (k, v) in [
            ("axes_dims_rope", json!([2, 4, 3, 1])),
            ("mlp_ratio", json!(2)),
            ("guidance_embeds", json!(!guided)),
            ("timestep_guidance_channels", json!(15)),
            ("num_layers", json!(0)),
        ] {
            let mut changed = cfg.clone();
            changed[k] = v;
            write(&dir, "config.json", changed);
            assert!(build().is_err(), "{k}");
        }
    }
    Ok(())
}
