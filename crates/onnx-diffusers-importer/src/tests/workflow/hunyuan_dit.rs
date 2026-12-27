use super::*;

fn weights(dir: &Path, styled: bool) {
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |tensor| {
            tensor("text_embedding_padding", &[7, 12]);
            tensor("time_extra_emb.pooler.positional_embedding", &[5, 16]);
            if styled {
                tensor("time_extra_emb.style_embedder.weight", &[1, 16]);
            }
            let mut layer = |key: &str, dims: &[usize]| {
                tensor(&format!("{key}.weight"), dims);
                tensor(&format!("{key}.bias"), &dims[..1]);
            };
            layer("pos_embed.proj", &[16, 2, 2, 2]);
            for (name, i, m, o) in [
                ("text_embedder", 16, 64, 12),
                ("time_extra_emb.timestep_embedder", 256, 16, 16),
                (
                    "time_extra_emb.extra_embedder",
                    if styled { 1560 } else { 8 },
                    64,
                    16,
                ),
            ] {
                layer(&format!("{name}.linear_1"), &[m, i]);
                layer(&format!("{name}.linear_2"), &[o, m]);
            }
            for k in ["q", "k", "v", "c"] {
                layer(
                    &format!("time_extra_emb.pooler.{k}_proj"),
                    &[if k == "c" { 8 } else { 16 }, 16],
                );
            }
            for i in 0..4 {
                let n = format!("blocks.{i}");
                if i == 3 {
                    layer(&format!("{n}.skip_norm"), &[32]);
                    layer(&format!("{n}.skip_linear"), &[16, 32]);
                }
                for key in ["norm1.norm", "norm2", "norm3"] {
                    layer(&format!("{n}.{key}"), &[16]);
                }
                layer(&format!("{n}.norm1.linear"), &[16, 16]);
                for (key, kv) in [("attn1", 16), ("attn2", 12)] {
                    for axis in ["q", "k"] {
                        layer(&format!("{n}.{key}.norm_{axis}"), &[8]);
                    }
                    for (name, width) in [("q", 16), ("k", kv), ("v", kv), ("out.0", 16)] {
                        layer(&format!("{n}.{key}.to_{name}"), &[16, width]);
                    }
                }
                layer(&format!("{n}.ff.net.0.proj"), &[64, 16]);
                layer(&format!("{n}.ff.net.2"), &[16, 64]);
            }
            layer("norm_out.linear", &[32, 16]);
            layer("proj_out", &[if styled { 16 } else { 8 }, 16]);
        },
    );
}

// Diffusers 0fe91f03 CPU, centered crop ((6,0),(27,32)) on a 2x3 grid.
#[test]
fn dual_caption_long_skip_and_optional_style() -> Result<()> {
    let references: [&[f32]; 2] = [
        &[
            0.695786, -0.367788, 0.698245, -0.373792, 0.700026, -0.379535, -0.719202, 0.096575,
            -0.718351, 0.100526, -0.717778, 0.10405, 0.704607, -0.384266, 0.687274, -0.370678,
            0.688362, -0.375823, -0.721856, 0.107452, -0.724495, 0.085609, -0.723762, 0.088375,
            0.444589, -0.727887, 0.440996, -0.727679, 0.437718, -0.72841, -0.097552, 0.962315,
            -0.09641, 0.958103, -0.094609, 0.953904, 0.427685, -0.723015, 0.434909, -0.71954,
            0.431714, -0.719602, -0.09313, 0.939812, -0.100549, 0.958337, -0.098844, 0.953976,
        ],
        &[
            0.812948, -0.882262, 0.814801, -0.881518, 0.816531, -0.881026, -0.442349, 0.182748,
            -0.443927, 0.187034, -0.444645, 0.191747, 0.820667, -0.886069, 0.806752, -0.887935,
            0.808015, -0.88734, -0.447041, 0.205008, -0.433642, 0.189205, -0.434115, 0.193535,
            0.714434, 0.078144, 0.711227, 0.079168, 0.708234, 0.081019, -0.591548, 0.685629,
            -0.591072, 0.689061, -0.591376, 0.691594, 0.699194, 0.083879, 0.704879, 0.076796,
            0.701967, 0.078511, -0.584976, 0.697108, -0.572251, 0.682664, -0.57197, 0.684388,
            -0.190408, 0.378467, -0.195684, 0.381375, -0.200806, 0.383808, -0.793969, -0.631472,
            -0.791167, -0.635003, -0.788577, -0.638325, -0.203649, 0.384998, -0.190565, 0.364637,
            -0.195103, 0.366332, -0.787652, -0.642828, -0.786976, -0.630292, -0.784106, -0.633581,
            -0.670632, 1.023758, -0.670291, 1.020058, -0.670899, 1.016287, 0.256286, -0.744224,
            0.257135, -0.746686, 0.258831, -0.749452, -0.666821, 1.003338, -0.663458, 1.01909,
            -0.663449, 1.015184, 0.261146, -0.756536, 0.254611, -0.745874, 0.256176, -0.748166,
        ],
    ];
    for (index, reference) in references.into_iter().enumerate() {
        let styled = index == 1;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({"_class_name":"HunyuanDiT2DModel","in_channels":2,"num_attention_heads":2,"attention_head_dim":8,"hidden_size":16,"num_layers":4,"patch_size":2,"sample_size":4,"text_len":3,"text_len_t5":4,"cross_attention_dim":12,"cross_attention_dim_t5":16,"pooled_projection_dim":8,"use_style_cond_and_image_meta_size":styled,"learn_sigma":styled,"activation_fn":"gelu-approximate","mlp_ratio":4.0,"norm_type":"layer_norm"});
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(&dir, styled);
        let build = |shape| {
            import_hunyuan_dit(
                &dir,
                shape,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(build([1, 5, 6]).is_err());
        let graph = build([1, 4, 6])?;
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(48), &[1, 2, 4, 6])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[3.7], &[1])?)
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(36), &[1, 3, 12])?,
        )
        .with_input(
            "encoder_hidden_states_t5",
            Tensor::from_slice_f32(&values(64), &[1, 4, 16])?,
        )
        .with_input(
            "text_embedding_mask",
            Tensor::from_slice_i64(&[1, 1, 0], &[1, 3])?,
        )
        .with_input(
            "text_embedding_mask_t5",
            Tensor::from_slice_i64(&[1, 0, 1, 0], &[1, 4])?,
        );
        if styled {
            req = req
                .with_input("style", Tensor::from_slice_i64(&[0], &[1])?)
                .with_input(
                    "image_meta_size",
                    Tensor::from_slice_f32(&[64., 96., 32., 48., 3., 4.], &[1, 6])?,
                );
        }
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[1, if styled { 4 } else { 2 }, 4, 6]);
        for (i, (a, e)) in y.to_vec_f32()?.iter().zip(reference).enumerate() {
            assert!((a - e).abs() < 5e-5, "{styled} {i}: {a} vs {e}");
        }
        cfg["learn_sigma"] = json!(!styled);
        write(root.path(), "transformer/config.json", cfg);
        assert!(build([1, 4, 6]).is_err());
    }
    Ok(())
}
