use super::*;

fn weights(dir: &Path, kv: usize, mixed: bool) {
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |tensor| {
            for i in usize::from(mixed)..2 {
                let n = format!("transformer_blocks.{i}.img_mlp.experts");
                tensor(&format!("{n}.gate_up_proj"), &[3, 16, 16]);
                tensor(&format!("{n}.down_proj"), &[3, 8, 16]);
            }
            let mut layer = |n: &str, s: &[usize], bias: bool| {
                tensor(&format!("{n}.weight"), s);
                if bias {
                    tensor(&format!("{n}.bias"), &s[..1]);
                }
            };
            layer(
                "time_text_embed.timestep_embedder.linear_1",
                &[64, 16],
                true,
            );
            layer(
                "time_text_embed.timestep_embedder.linear_2",
                &[16, 64],
                true,
            );
            layer("time_text_embed.norm", &[16], false);
            layer("txt_norm", &[10], false);
            layer("img_in", &[16, 4], true);
            for i in 0..2 {
                let n = format!("transformer_blocks.{i}");
                layer(&format!("{n}.img_mod.1"), &[64, 16], true);
                layer(&format!("{n}.encoder_proj"), &[16, 10], true);
                for k in ["norm_q", "norm_k", "norm_added_q", "norm_added_k"] {
                    layer(&format!("{n}.attn.{k}"), &[8], false);
                }
                for k in ["to_q", "to_out.0"] {
                    layer(&format!("{n}.attn.{k}"), &[16, 16], false);
                }
                for k in ["to_k", "to_v", "add_k_proj", "add_v_proj"] {
                    layer(&format!("{n}.attn.{k}"), &[8 * kv, 16], false);
                }
                let mlp = format!("{n}.img_mlp");
                let (stem, f) = if mixed && i == 0 {
                    (mlp, 128)
                } else {
                    layer(&format!("{mlp}.gate"), &[3, 32], false);
                    (format!("{mlp}.shared_expert"), 8)
                };
                layer(&format!("{stem}.net.0.proj"), &[2 * f, 16], false);
                layer(&format!("{stem}.net.2"), &[16, f], false);
            }
            layer("norm_out.linear", &[32, 16], true);
            layer("proj_out", &[3, 16], false);
        },
    );
}

// Diffusers 0fe91f03 CPU. Each expert picks two then three tokens per image.
// Alternate softmax routing with a dense first block and sigmoid routing.
#[test]
fn expert_choice_across_batches_and_attention_groups() -> Result<()> {
    let mut comparisons = References::default();
    let references: [[f32; 36]; 4] = [
        [
            -0.443867, 0.448423, 1.867608, -0.905044, 0.20191, 2.436342, -1.145519, 0.104319,
            2.436522, -1.14572, 0.032233, 2.093523, -1.086811, -0.428066, 2.065252, -0.466292,
            0.46553, 1.925556, -0.578908, 0.321623, 2.13764, -1.111147, -0.106819, 2.355192,
            -1.034794, -0.18433, 1.909196, -0.900223, -0.40903, 2.095701, -0.428171, 0.338677,
            1.880656, -0.983244, 0.002178, 2.489871,
        ],
        [
            -0.54425, 0.217127, 1.815116, -0.527125, 0.318054, 1.935147, -0.438143, 0.17692,
            1.460963, -0.440859, -0.042143, 1.047137, -0.61113, -0.458933, 1.30591, -0.547053,
            0.235207, 1.854643, -0.551117, 0.494955, 1.739629, -0.412372, 0.194255, 0.786507,
            -0.43736, -0.171785, 0.531691, -0.509369, -0.791816, 1.738903, -0.548231, 0.37108,
            2.035519, -0.519296, 0.432905, 1.470446,
        ],
        [
            -0.658488, 0.41094, 2.08578, -1.013578, 0.234076, 2.441372, -1.20899, 0.194726,
            2.508164, -1.251767, 0.145575, 2.280495, -1.172643, -0.325653, 2.185427, -0.690723,
            0.394088, 2.147349, -0.922198, 0.18189, 2.419787, -1.217057, 0.023439, 2.50991,
            -1.208176, -0.02335, 2.189446, -0.988539, -0.267355, 2.096293, -0.733866, 0.243981,
            2.206529, -1.106304, 0.077103, 2.516389,
        ],
        [
            -0.500281, 0.096632, 1.47151, -0.474733, 0.046027, 1.397461, -0.511484, 0.009668,
            1.402277, -0.612652, -0.067425, 1.380032, -0.708776, -0.539233, 1.317286, -0.494426,
            0.075761, 1.44753, -0.428009, -0.012537, 1.52459, -0.488762, -0.186674, 1.333614,
            -0.584385, -0.37385, 1.116674, -0.371477, -0.775314, 1.074598, -0.433992, 0.021067,
            1.624842, -0.432451, -0.051079, 1.478538,
        ],
    ];
    for (index, expected) in references.into_iter().enumerate() {
        let kv = 2 - index / 2;
        let mixed = index % 2 == 1;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({"_class_name":"NucleusMoEImageTransformer2DModel","in_channels":4,"out_channels":3,"patch_size":1,"num_layers":2,"attention_head_dim":8,"num_attention_heads":2,"num_key_value_heads":kv,"joint_attention_dim":10,"axes_dims_rope":[2,2,4],"mlp_ratio":12.0,"moe_enabled":true,"dense_moe_strategy":if mixed{"leave_first_block_dense"}else{"all_moe"},"num_experts":3,"moe_intermediate_dim":8,"capacity_factors":[1.,1.5],"use_sigmoid":mixed,"route_scale":1.5,"use_grouped_mm":false});
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(&dir, kv, mixed);
        let build = || {
            import_nucleus_image(
                &dir,
                FlowGeometry {
                    batch: 2,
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
        let graph = build()?;
        let nodes = graph.graph.nodes();

        assert_eq!(
            nodes.values().filter(|n| n.op_type == "TopK").count(),
            2 - usize::from(mixed)
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "hidden_states",
            Tensor::from_slice_f32(&values(48), &[2, 6, 4])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(60), &[2, 3, 10])?,
        )
        .with_input(
            "encoder_hidden_states_mask",
            Tensor::from_slice_f32(&[1.; 6], &[2, 3])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[0.25, 0.625], &[2])?);
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[2, 6, 3]);
        comparisons.compare(
            &y.to_vec_f32()?,
            &expected,
            5e-5,
            format_args!("{kv} {mixed}"),
        );

        for (key, v) in [
            ("num_key_value_heads", json!(3)),
            ("capacity_factors", json!([1.])),
            ("capacity_factors", json!(4.)),
            ("moe_intermediate_dim", json!(9)),
        ] {
            let old = cfg[key].take();
            cfg[key] = v;
            write(root.path(), "transformer/config.json", cfg.clone());
            assert!(build().is_err(), "{key}");
            cfg[key] = old;
        }
    }
    comparisons.finish()
}
