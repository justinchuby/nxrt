use super::{
    refiners::{TensorWriter, linear},
    *,
};

fn weights(t: &mut TensorWriter<'_>, guided: bool) {
    t("patch_embed.proj.weight", &[16, 2, 2, 2]);
    t("patch_embed.proj.bias", &[16]);
    let mut embed = |n: &str, i| {
        linear(t, &format!("{n}.linear_1"), i, 16);
        linear(t, &format!("{n}.linear_2"), 16, 16);
    };
    embed("caption_projection", 10);
    if guided {
        embed("time_embed.timestep_embedder", 256);
        embed("time_embed.guidance_embedder", 256);
    } else {
        embed("time_embed.emb.timestep_embedder", 256);
    }
    linear(t, "time_embed.linear", 16, 96);
    t("caption_norm.weight", &[16]);
    for i in 0..2 {
        let n = format!("transformer_blocks.{i}");
        t(&format!("{n}.scale_shift_table"), &[6, 16]);
        for j in [1, 2] {
            for k in ["to_q", "to_k", "to_v", "to_out.0"] {
                let key = format!("{n}.attn{j}.{k}");
                if j == 1 && !guided && k != "to_out.0" {
                    t(&format!("{key}.weight"), &[16, 16]);
                } else {
                    linear(t, &key, 16, 16);
                }
            }
        }
        for (key, shape) in [
            ("conv_inverted", [80, 16, 1, 1]),
            ("conv_depth", [80, 1, 3, 3]),
        ] {
            t(&format!("{n}.ff.{key}.weight"), &shape);
            t(&format!("{n}.ff.{key}.bias"), &[80]);
        }
        t(&format!("{n}.ff.conv_point.weight"), &[16, 40, 1, 1]);
    }
    t("scale_shift_table", &[2, 16]);
    linear(t, "proj_out", 16, 4);
}

#[test]
fn sana_matches_guided_and_plain_predictions() -> Result<()> {
    // Diffusers 0fe91f03 SanaTransformer2DModel.eval(), FP32, distinct_weights.
    for (batch, reference) in [
        (
            1,
            &[
                -0.1686408, 1.095458, -0.0285922, 0.9926887, -0.6952631, -0.7622914, -0.8233074,
                -0.8087257, 0.027841, 1.0328317, 0.0147417, 0.9975675, -0.7684652, -0.8048172,
                -0.7569652, -0.710083,
            ][..],
        ),
        (
            2,
            &[
                0.0347552, 0.2778932, 0.0802262, 0.3509412, -0.3543711, -1.3512172, -0.4458288,
                -1.5219843, 0.1833589, 0.0884099, 0.1383969, 0.140944, -0.1759146, -1.317103,
                -0.1522838, -1.4214659, 0.0651076, 0.0452702, -0.0614319, 0.1360716, -0.2800865,
                -1.1829994, -0.2167131, -1.3420272, 0.0344163, 0.2615116, 0.0238427, 0.4028457,
                -0.1984479, -1.2913934, -0.1656482, -1.5127898,
            ][..],
        ),
    ] {
        let guided = batch == 2;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({"_class_name":"SanaTransformer2DModel","sample_size":4,"patch_size":2,"in_channels":2,"out_channels":1,"num_layers":2,"num_attention_heads":2,"attention_head_dim":8,"num_cross_attention_heads":4,"cross_attention_head_dim":4,"cross_attention_dim":16,"caption_channels":10,"mlp_ratio":2.5,"guidance_embeds":guided,"attention_bias":guided,"interpolation_scale":guided.then_some(2),"norm_elementwise_affine":false,"norm_eps":1e-6});
        write(&dir, "config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            "F32",
            distinct_weights,
            |t| weights(t, guided),
        );
        let build = || {
            SanaImage {
                batch,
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
        let count = |name: &str| {
            model
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == name)
                .count()
        };
        assert_eq!(count("Attention"), 2);
        assert_eq!(count("MatMul"), 4);
        let mut engine = package(root.path(), model.into_transformer()?)?;
        let b = batch as i64;
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(batch * 32), &[b, 2, 4, 4])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(batch * 30), &[b, 3, 10])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(&[1., 1., 1., 1., 0., 0.][..batch * 3], &[b, 3])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[0.431, 0.731][..batch], &[b])?,
        );
        if guided {
            req = req.with_input("guidance", Tensor::from_slice_f32(&[2., 3.], &[2])?);
        }
        let y = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(y.len(), reference.len());
        for (i, (a, b)) in y.iter().zip(reference).enumerate() {
            assert!((a - b).abs() < 4e-5, "batch {batch} index {i}: {a} vs {b}");
        }
        for (key, value) in [
            ("qk_norm", json!("rms_norm")),
            ("mlp_ratio", json!(3)),
            ("num_cross_attention_heads", json!(2)),
            ("patch_size", json!(0)),
            ("interpolation_scale", json!(-1)),
        ] {
            let mut changed = cfg.clone();
            changed[key] = value;
            write(&dir, "config.json", changed);
            assert!(build().is_err(), "{key}");
        }
    }
    Ok(())
}
