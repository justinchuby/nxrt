use super::*;

fn weights(dir: &Path, singles: usize, routed: bool) {
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |tensor| {
            let mut linear = |n: &str, o: usize, i: usize, bias: bool| {
                tensor(&format!("{n}.weight"), &[o, i]);
                if bias {
                    tensor(&format!("{n}.bias"), &[o]);
                }
            };
            for (stem, width) in [
                ("t_embedder.timestep_embedder", 256),
                ("p_embedder.pooled_embedder", 6),
            ] {
                linear(&format!("{stem}.linear_1"), 16, width, true);
                linear(&format!("{stem}.linear_2"), 16, 16, true);
            }
            linear("x_embedder.proj", 16, 8, true);
            linear("final_layer.linear", 12, 16, true);
            linear("final_layer.adaLN_modulation.1", 32, 16, true);
            for i in 0..=singles + 1 {
                linear(
                    &format!("caption_projection.{i}.linear"),
                    16,
                    if i > singles { 10 } else { 12 },
                    false,
                );
            }
            for i in 0..=singles {
                let n = if i == 0 {
                    "double_stream_blocks.0.block".to_owned()
                } else {
                    format!("single_stream_blocks.{}.block", i - 1)
                };
                linear(
                    &format!("{n}.adaLN_modulation.1"),
                    if i == 0 { 192 } else { 96 },
                    16,
                    true,
                );
                for suffix in if i == 0 { &["", "_t"][..] } else { &[""][..] } {
                    for k in ["q", "k", "v", "out"] {
                        linear(&format!("{n}.attn1.to_{k}{suffix}"), 16, 16, true);
                    }
                }
                if routed {
                    linear(&format!("{n}.ff_i.gate"), 3, 16, false);
                }
                let mut mlp = |stem: &str| {
                    for k in [1, 3] {
                        linear(&format!("{n}.{stem}.w{k}"), 256, 16, false);
                    }
                    linear(&format!("{n}.{stem}.w2"), 16, 256, false);
                };
                if i == 0 {
                    mlp("ff_t");
                }
                if routed {
                    mlp("ff_i.shared_experts");
                    for j in 0..3 {
                        mlp(&format!("ff_i.experts.{j}"));
                    }
                } else {
                    mlp("ff_i");
                }
            }
            for i in 0..=singles {
                let n = if i == 0 {
                    "double_stream_blocks.0.block".to_owned()
                } else {
                    format!("single_stream_blocks.{}.block", i - 1)
                };
                for suffix in if i == 0 { &["", "_t"][..] } else { &[""][..] } {
                    for k in ["q", "k"] {
                        tensor(&format!("{n}.attn1.{k}_rms_norm{suffix}.weight"), &[16]);
                    }
                }
            }
        },
    );
}

// Diffusers 0fe91f03 CPU. Dense, top-one, top-two and a padded
// rectangular grid that carries the text stream through two single blocks.
#[test]
fn layered_captions_and_sparse_routing() -> Result<()> {
    let cases: [&[f32]; 4] = [
        &[
            -0.894929, 0.187313, -0.4243, 0.832282, -0.605963, 0.318393, -1.094472, 0.243602,
            0.297737, 0.50361, 0.773444, 0.237479, -0.449133, -0.4022, -0.212918, -0.695368,
            -0.552467, -0.489583, -0.840776, -0.33096, -0.263399, -0.21078, -0.903518, -0.251289,
            -0.246491, -0.314439, -0.313738, -0.244432, -0.169422, -0.554411, 0.151511, -0.436043,
            -0.067094, 0.383271, -0.183436, 0.907815, 0.037037, -0.271555, -0.10008, 0.465756,
            -0.77187, 0.03434, -1.037598, -0.152981, -0.65983, 1.496079, -0.911839, 1.275406,
        ],
        &[
            -0.255102, 0.833178, -0.74591, 0.46152, 0.017614, 0.182061, 0.206267, 0.761482,
            0.821511, -0.602917, 0.39095, -0.386594, 0.05051, 0.363146, 0.034437, -0.605148,
            -0.433804, -0.904818, -0.270975, -1.176836, -0.839154, -0.549373, -0.640506, -0.758253,
            -0.035786, -1.314365, -0.418513, -0.75199, -0.423704, -1.147308, -0.151429, -0.718518,
            -0.109495, 0.403774, 0.481996, -0.056213, 0.041602, -0.37485, 0.639128, -0.822583,
            0.077209, 0.209496, -0.914591, 0.747014, 0.231116, -0.321622, -0.772437, 0.304377,
        ],
        &[
            -0.175067, -0.522587, -0.289429, -0.534488, 0.239482, 1.091432, 0.406035, 1.197401,
            0.482326, -0.69863, 0.053751, -0.535406, 0.064643, 0.388326, 0.139981, -0.653564,
            0.373843, -1.54524, 0.001553, -1.491008, -0.425708, -1.373265, -0.271926, -1.229003,
            -0.076992, -1.229888, -0.340117, -0.59564, -0.36346, -1.19284, 0.027453, -0.65763,
            0.808967, -0.00776, 0.919266, -0.287459, 0.96461, -0.969207, 1.077073, -0.992747,
            0.09485, 0.29124, -0.960005, 0.734306, 0.244987, -0.623551, -0.816351, 0.049592,
        ],
        &[
            -0.680075, -1.023062, 0.534939, -0.869536, 0.598406, 0.67483, 0.078662, 0.156361,
            0.424429, -1.481784, 0.028318, -1.535917, 0.303531, -1.148005, -0.076917, -1.16842,
            0.403729, -0.323339, -0.147524, 0.708699, 0.565054, -0.971102, -0.002591, -0.375204,
        ],
    ];
    for (case, expected) in cases.into_iter().enumerate() {
        let rect = case == 3;
        let singles = if rect { 2 } else { 1 };
        let rows = if rect { 1 } else { 2 };
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({"_class_name":"HiDreamImageTransformer2DModel","in_channels":2,"out_channels":3,"patch_size":2,"num_layers":1,"num_single_layers":singles,"attention_head_dim":8,"num_attention_heads":2,"caption_channels":[10,12],"text_emb_dim":6,"num_routed_experts":if case==0{0}else{3},"num_activated_experts":case.min(2),"axes_dims_rope":[2,2,4],"max_resolution":[4,4],"llama_layers":if rect{vec![2,0,1]}else{vec![-1,0]}});
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(&dir, singles, case != 0);
        let build = || {
            import_hidream(
                &dir,
                HiDreamGeometry {
                    grid: FlowGeometry {
                        batch: 1,
                        rows,
                        columns: 2,
                        text_tokens: 2,
                    },
                    llama_tokens: 3,
                    llama_states: 3,
                },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build()?;
        assert_eq!(
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "TopK")
                .count(),
            if case == 0 { 0 } else { singles + 1 }
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "hidden_states",
            Tensor::from_slice_f32(&values(16 * rows), &[1, 2, 2 * rows as i64, 4])?,
        )
        .with_input(
            "encoder_hidden_states_t5",
            Tensor::from_slice_f32(&values(20), &[1, 2, 10])?,
        )
        .with_input(
            "encoder_hidden_states_llama3",
            Tensor::from_slice_f32(&values(108), &[3, 1, 3, 12])?,
        )
        .with_input(
            "pooled_embeds",
            Tensor::from_slice_f32(&values(6), &[1, 6])?,
        )
        .with_input("timesteps", Tensor::from_slice_f32(&[250.], &[1])?);
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[1, 3, 2 * rows as i64, 4]);
        let actual = y.to_vec_f32()?;
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 5e-5, "{case} {i}: {a} vs {e}");
        }
        for (key, v) in [
            ("llama_layers", json!([3, 0])),
            ("num_routed_experts", json!(1)),
            ("text_emb_dim", json!(5)),
        ] {
            let old = cfg[key].take();
            cfg[key] = v;
            write(root.path(), "transformer/config.json", cfg.clone());
            assert!(build().is_err(), "{key}");
            cfg[key] = old;
        }
    }
    Ok(())
}
