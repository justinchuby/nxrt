use super::*;

fn weights(dir: &Path, kv: usize) {
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |tensor| {
            for i in 0..2 {
                tensor(
                    &format!("transformer_blocks.{i}.scale_shift_table"),
                    &[6, 16],
                );
            }
            tensor("final_layer.scale_shift_table", &[2, 16]);
            let mut layer = |n: &str, s: &[usize], bias: bool| {
                tensor(&format!("{n}.weight"), s);
                if bias {
                    tensor(&format!("{n}.bias"), &s[..1]);
                }
            };
            layer("img_in", &[16, 4], true);
            layer("time_mod_proj", &[96, 16], true);
            layer("text_fusion.projector", &[1, 3], false);
            layer("txt_in.norm", &[12], false);
            for n in ["time_embed", "txt_in"] {
                layer(&format!("{n}.linear_1"), &[16, 12], true);
                layer(&format!("{n}.linear_2"), &[16, 16], true);
            }
            for (n, d) in [
                ("text_fusion.layerwise_blocks.0", 12),
                ("text_fusion.refiner_blocks.0", 12),
                ("transformer_blocks.0", 16),
                ("transformer_blocks.1", 16),
            ] {
                for i in 1..=2 {
                    layer(&format!("{n}.norm{i}"), &[d], false);
                }
                for k in ["q", "k"] {
                    layer(&format!("{n}.attn.norm_{k}"), &[d / 2], false);
                }
                for k in ["q", "gate", "out.0"] {
                    layer(&format!("{n}.attn.to_{k}"), &[d, d], false);
                }
                for k in ["k", "v"] {
                    layer(&format!("{n}.attn.to_{k}"), &[kv * d / 2, d], false);
                }
                for k in ["gate", "up"] {
                    layer(&format!("{n}.ff.{k}"), &[2 * d, d], false);
                }
                layer(&format!("{n}.ff.down"), &[d, 2 * d], false);
            }
            layer("final_layer.norm", &[16], false);
            layer("final_layer.linear", &[4, 16], true);
        },
    );
}

// Diffusers 0fe91f03 CPU. Three encoder layers per token, followed by
// one token refiner and two image/text blocks on a 2x3 grid.
#[test]
fn layered_fusion_gqa_and_masked_keys() -> Result<()> {
    let mut comparisons = References::default();
    let references: [[f32; 48]; 2] = [
        [
            -0.183483, 0.04536, -1.000695, -1.378835, -0.395486, -0.02772, -0.892063, -1.355994,
            -0.569576, -0.157202, -0.796556, -1.272163, -0.630802, -0.416713, -0.642716, -1.030393,
            -0.814891, -0.335819, -0.712846, -1.047838, -0.277637, 0.050717, -0.969834, -1.386502,
            -0.401384, -0.09253, -0.792705, -1.276683, -0.562494, -0.22586, -0.699589, -1.161121,
            -0.686875, -0.409138, -0.547426, -0.908582, -0.724704, -0.229625, -0.67193, -1.059973,
            -0.299734, -0.002417, -0.872747, -1.333301, -0.457177, -0.096943, -0.772323, -1.270738,
        ],
        [
            0.071975, -0.109807, -1.072551, -1.262684, -0.07644, -0.246823, -0.985195, -1.230446,
            -0.224409, -0.392515, -0.876097, -1.153971, -0.369503, -0.582324, -0.713739, -0.889751,
            -0.536764, -0.477666, -0.838248, -0.937107, 0.046526, -0.142132, -1.062421, -1.252714,
            -0.132594, -0.235062, -0.854898, -1.212358, -0.238694, -0.37736, -0.773445, -1.098733,
            -0.335853, -0.535386, -0.624459, -0.848609, -0.50648, -0.340458, -0.701847, -0.992058,
            -0.004668, -0.152718, -0.954428, -1.24095, -0.157129, -0.27235, -0.84476, -1.181454,
        ],
    ];
    for (index, expected) in references.into_iter().enumerate() {
        let kv = index + 1;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({
            "_class_name":"Krea2Transformer2DModel","in_channels":4,"num_layers":2,
            "attention_head_dim":8,"num_attention_heads":2,"num_key_value_heads":kv,
            "intermediate_size":32,"timestep_embed_dim":12,"text_hidden_dim":12,
            "num_text_layers":3,"text_num_attention_heads":2,"text_num_key_value_heads":kv,
            "text_intermediate_size":24,"num_layerwise_text_blocks":1,"num_refiner_text_blocks":1,
            "axes_dims_rope":[2,2,4],"rope_theta":1000.0,"norm_eps":1e-5
        });
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(&dir, kv);
        let build = || {
            import_krea2(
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
            nodes.values().filter(|n| n.op_type == "Attention").count(),
            4
        );
        assert!(nodes.values().any(|n| n.op_type == "Gemm"
            && matches!(n.attr("transA"), Some(nxrt_ir::Attribute::Int(1)))
            && matches!(n.attr("transB"), Some(nxrt_ir::Attribute::Int(1)))));
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let mut caption = values(216);
        for replay in [false, true] {
            if replay {
                caption[36..72].fill(5.);
                caption[180..].fill(-2.);
            }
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
                Tensor::from_slice_f32(&caption, &[2, 3, 3, 12])?,
            )
            .with_input(
                "encoder_attention_mask",
                Tensor::from_slice_f32(&[1., 0., 1., 1., 1., 0.], &[2, 3])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[0.25, 0.625], &[2])?);
            let result = engine.run_pipeline_outputs(req)?;
            let y = result.aggregate("noise_pred").unwrap();
            assert_eq!(y.shape(), &[2, 6, 4]);
            comparisons.compare(
                &y.to_vec_f32()?,
                &expected,
                5e-5,
                format_args!("{kv} {replay}"),
            );
        }
        cfg["text_num_key_value_heads"] = json!(3);
        write(root.path(), "transformer/config.json", cfg.clone());
        assert!(build().is_err());
        cfg["text_num_key_value_heads"] = json!(kv);
        cfg["num_text_layers"] = json!(4);
        write(root.path(), "transformer/config.json", cfg);
        assert!(build().is_err());
    }
    comparisons.finish()
}
