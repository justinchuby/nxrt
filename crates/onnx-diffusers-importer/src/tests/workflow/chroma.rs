use super::*;

// Diffusers 0fe91f0 CPU. Two independent timesteps and two blocks of each kind.
#[test]
fn native_chroma_distilled_modulation() -> Result<()> {
    let reference = [
        -0.0858196, 1.2384124, -0.9330021, -0.1666718, -0.1459655, 1.2320806, -0.9075557,
        -0.0832475, -0.234466, 1.2100104, -0.8534923, 0.0593967, -0.3529336, 1.1711226, -0.7820731,
        0.2595086, -0.3031643, 1.2259341, -0.809247, 0.214791, -0.0973479, 1.2396607, -0.9295561,
        -0.1544732, 0.1252189, 1.0456041, -0.8591331, -0.0567642, 0.061865, 0.9346557, -0.8240089,
        0.0944361, 0.0416697, 0.7986622, -0.862146, 0.2091753, 0.1899678, 0.907248, -0.9425452,
        0.03606, 0.175378, 1.0883853, -0.885668, -0.1486578, 0.1140013, 1.0221851, -0.8531109,
        -0.0262854,
    ];
    for (batch, dtype) in [(1usize, "F32"), (2, "BF16")] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({
            "_class_name":"ChromaTransformer2DModel","patch_size":1,"in_channels":4,"out_channels":4,
            "num_layers":2,"num_single_layers":2,"attention_head_dim":8,"num_attention_heads":2,
            "joint_attention_dim":6,"axes_dims_rope":[2,4,2],"approximator_num_channels":16,
            "approximator_hidden_dim":12,"approximator_layers":2
        });
        write(root.path(), "transformer/config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            dtype,
            distinct_weights,
            |tensor| {
                let mut pair = |name: &str, dims: &[usize], bias: bool| {
                    tensor(&format!("{name}.weight"), dims);
                    if bias {
                        tensor(&format!("{name}.bias"), &dims[..1]);
                    }
                };
                let stem = "distilled_guidance_layer";
                pair(&format!("{stem}.in_proj"), &[12, 16], true);
                pair(&format!("{stem}.out_proj"), &[16, 12], true);
                for i in 0..2 {
                    pair(&format!("{stem}.norms.{i}"), &[12], false);
                    for k in [1, 2] {
                        pair(&format!("{stem}.layers.{i}.linear_{k}"), &[12, 12], true);
                    }
                    crate::tests::flow::packed_blocks(&mut pair, i, 64);
                }
                pair("x_embedder", &[16, 4], true);
                pair("context_embedder", &[16, 6], true);
                pair("proj_out", &[4, 16], true);
            },
        );
        let build = || {
            import_chroma(
                &dir,
                FlowGeometry {
                    batch,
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
        assert_eq!(count("Split"), 1);
        let mut engine = package(root.path(), model.into_transformer()?)?;
        let b = batch as i64;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(batch * 24), &[b, 6, 4])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(batch * 18), &[b, 3, 6])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(&[1., 1., 1., 1., 0., 1.][..batch * 3], &[b, 3])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[0.431, 0.731][..batch], &[b])?,
        );
        let y = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(y.len(), batch * 24);
        for (i, (a, b)) in y.iter().zip(reference).enumerate() {
            assert!((a - b).abs() < 3e-5, "{dtype} index {i}: {a} vs {b}");
        }
        for (k, v) in [
            ("axes_dims_rope", json!([2, 3, 3])),
            ("approximator_hidden_dim", json!(13)),
            ("approximator_num_channels", json!(12)),
            ("approximator_layers", json!(3)),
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
