use super::*;

fn weights(dir: &Path) {
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |tensor| {
            tensor("patch_embedding.pos_embed", &[1, 25, 16]);
            tensor("embed_tokens.weight", &[16, 16]);
            let mut layer = |name: &str, s: &[usize], bias: bool| {
                tensor(&format!("{name}.weight"), s);
                if bias {
                    tensor(&format!("{name}.bias"), &s[..1]);
                }
            };
            for kind in ["input", "output"] {
                layer(
                    &format!("patch_embedding.{kind}_image_proj"),
                    &[16, 2, 2, 2],
                    true,
                );
            }
            for name in ["time_token", "t_embedder"] {
                layer(&format!("{name}.linear_1"), &[16, 12], true);
                layer(&format!("{name}.linear_2"), &[16, 16], true);
            }
            for i in 0..2 {
                let n = format!("layers.{i}");
                for k in ["input", "post_attention"] {
                    layer(&format!("{n}.{k}_layernorm"), &[16], false);
                }
                for k in ["q", "k", "v", "out.0"] {
                    layer(&format!("{n}.self_attn.to_{k}"), &[16, 16], false);
                }
                layer(&format!("{n}.mlp.gate_up_proj"), &[48, 16], false);
                layer(&format!("{n}.mlp.down_proj"), &[16, 24], false);
            }
            layer("norm", &[16], false);
            layer("norm_out.linear", &[32, 16], true);
            layer("proj_out", &[8, 16], true);
        },
    );
}

// Diffusers 0fe91f03 CPU with explicit placeholder tokens and a dense
// causal mask made bidirectional within each image. Length 11 selects
// short factors, while either insertion switches to long factors.
#[test]
fn interleaved_omnigen_reference_spans() -> Result<()> {
    let expected: [[f32; 48]; 3] = [
        [
            -0.659596, 0.153871, -0.910042, 0.331408, -1.122864, -0.178622, 0.435697, -0.392875,
            0.376978, -0.938731, 0.699495, -1.117211, -1.062958, 1.075821, -0.9128, 0.774861,
            -0.805621, 0.709183, 0.118242, -0.947027, 0.196247, -0.683311, 0.211871, -0.81781,
            -2.477252, 1.296847, -2.052243, 1.476602, -2.044148, 1.903845, 0.032993, -2.053348,
            -0.128269, -1.267269, 0.0799, -2.148361, -2.300967, 2.131886, -1.934736, 1.167045,
            -1.90174, 1.292468, -0.214347, -2.424342, -0.11413, -2.099053, -0.167018, -1.744998,
        ],
        [
            -0.655693, 0.148511, -0.908271, 0.327676, -1.11555, -0.184432, 0.444933, -0.391612,
            0.386362, -0.941807, 0.703999, -1.115441, -1.06277, 1.079535, -0.912428, 0.773399,
            -0.806008, 0.707966, 0.133382, -0.953515, 0.203591, -0.685413, 0.21854, -0.82149,
            -2.489073, 1.28863, -2.062842, 1.47161, -2.042066, 1.886653, 0.038262, -2.055385,
            -0.124068, -1.26522, 0.083322, -2.139953, -2.32718, 2.135461, -1.944366, 1.160725,
            -1.910853, 1.288528, -0.207384, -2.439929, -0.110347, -2.104743, -0.16394, -1.748867,
        ],
        [
            -0.659453, 0.142519, -0.91265, 0.319602, -1.118498, -0.190549, 0.434708, -0.398759,
            0.381416, -0.945588, 0.696186, -1.118817, -1.061619, 1.047179, -0.913226, 0.761011,
            -0.810141, 0.699754, 0.12424, -0.955032, 0.198434, -0.689028, 0.216689, -0.825959,
            -2.493283, 1.301107, -2.083316, 1.489859, -2.067545, 1.905376, 0.034059, -2.066032,
            -0.125017, -1.291124, 0.080641, -2.163095, -2.347553, 2.146041, -1.95946, 1.175977,
            -1.934179, 1.307681, -0.208519, -2.4571, -0.11183, -2.116971, -0.164017, -1.770805,
        ],
    ];
    let refs = [
        OmniReference {
            after_tokens: 1,
            rows: 1,
            columns: 2,
        },
        OmniReference {
            after_tokens: 3,
            rows: 2,
            columns: 1,
        },
    ];
    for (count, reference) in expected.into_iter().enumerate() {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({
            "_class_name":"OmniGenTransformer2DModel","in_channels":2,"patch_size":2,
            "hidden_size":16,"rms_norm_eps":1e-5,"num_attention_heads":2,
            "num_key_value_heads":2,"intermediate_size":24,"num_layers":2,
            "pad_token_id":0,"vocab_size":16,"max_position_embeddings":44,
            "original_max_position_embeddings":11,"rope_base":10000,
            "rope_scaling":{"short_factor":[1.,1.,1.,1.],"long_factor":[1.5,2.,2.5,3.]},
            "pos_embed_max_size":5,"time_step_dim":12,"flip_sin_to_cos":true,
            "downscale_freq_shift":0,"timestep_activation_fn":"silu"
        });
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(&dir);
        let build = |images: &[OmniReference]| {
            import_omnigen(
                &dir,
                FlowGeometry {
                    batch: 1,
                    text_tokens: 4,
                    rows: 2,
                    columns: 3,
                },
                images,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(build(&[refs[1], refs[0]]).is_err());
        assert!(
            build(&[OmniReference {
                after_tokens: 5,
                ..refs[0]
            }])
            .is_err()
        );
        let model = build(&refs[..count])?;
        let nodes = model.graph.nodes();
        assert_eq!(
            nodes.values().filter(|n| n.op_type == "Attention").count(),
            (2 + 2 * count) * 2
        );
        // Each text run after a reference needs the nonzero causal offset.
        assert_eq!(
            nodes
                .values()
                .filter(
                    |n| n.op_type == "Attention" && n.inputs().get(6).is_some_and(Option::is_some)
                )
                .count(),
            count * 2
        );
        let mut engine = package(root.path(), model.into_transformer()?)?;
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "hidden_states",
            Tensor::from_slice_f32(&values(48), &[1, 2, 4, 6])?,
        )
        .with_input(
            "input_ids",
            Tensor::from_slice_i64(&[1, 3, 7, 11], &[1, 4])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[3.25], &[1])?);
        if count > 0 {
            req = req.with_input(
                "reference_0",
                Tensor::from_slice_f32(&values(16), &[1, 2, 2, 4])?,
            );
        }
        if count > 1 {
            let second: Vec<_> = values(16).iter().map(|x| -x).collect();
            req = req.with_input(
                "reference_1",
                Tensor::from_slice_f32(&second, &[1, 2, 4, 2])?,
            );
        }
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[1, 2, 4, 6]);
        for (i, (a, e)) in y.to_vec_f32()?.iter().zip(reference).enumerate() {
            assert!((a - e).abs() < 5e-5, "{count} {i}: {a} vs {e}");
        }
        cfg["rope_scaling"]["long_factor"] = json!([1., 2.]);
        write(root.path(), "transformer/config.json", cfg);
        assert!(build(&refs[..count]).is_err());
    }
    Ok(())
}
