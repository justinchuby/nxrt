use super::*;

fn weights(dir: &Path, v46: bool) {
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |tensor| {
            let mut layer = |n: &str, s: &[usize], bias: bool| {
                tensor(&format!("{n}.weight"), s);
                if bias {
                    tensor(&format!("{n}.bias"), &s[..1]);
                }
            };
            layer("input_proj", &[24, 4], true);
            layer("llm_cond_norm", &[10], false);
            layer("llm_cond_proj", &[24, 10], true);
            layer("t_embedding.mlp_in", &[24, 24], true);
            layer("t_embedding.mlp_out", &[24, 24], true);
            layer("adaln_proj", &[8, 24], true);
            layer("embed_image_indicator", &[2, 24], false);
            if v46 {
                layer("ref_latent_proj", &[24, 6], true);
                layer("reference_latent_indicator", &[2, 24], false);
            }
            for i in 0..2 {
                let n = format!("layers.{i}");
                for key in [
                    "attention_norm1",
                    "attention_norm2",
                    "ffn_norm1",
                    "ffn_norm2",
                ] {
                    layer(&format!("{n}.{key}"), &[24], false);
                }
                for axis in ["q", "k"] {
                    layer(&format!("{n}.attention.norm_{axis}"), &[12], false);
                }
                for key in ["q", "k", "v", "out.0"] {
                    layer(&format!("{n}.attention.to_{key}"), &[24, 24], false);
                }
                for key in [1, 3] {
                    layer(&format!("{n}.feed_forward.w{key}"), &[32, 24], false);
                }
                layer(&format!("{n}.feed_forward.w2"), &[24, 32], false);
                layer(&format!("{n}.adaln_modulation"), &[96, 8], true);
            }
            layer("final_layer.linear", &[4, 24], true);
            layer("final_layer.adaln_modulation", &[24, 8], true);
        },
    );
}

// Diffusers 0fe91f03 CPU. Upstream uses role indicators [3,3,(5,5),2,2,2,2]
// and pads the modality inputs. Compare all rows, including conditioning.
#[test]
fn compact_ideogram_generation_and_edit() -> Result<()> {
    let expected: [&[f32]; 3] = [
        &[
            -0.9238715, 1.8638086, 0.4348359, -1.9027863, -0.9791729, 1.7813065, 0.721316,
            -2.0360613, -0.4047653, 0.4864024, 0.6815957, -0.5059242, -0.6126402, 0.4942448,
            0.6508666, -0.69347, -0.8722609, 0.3848638, 0.6412084, -0.8845637, -1.0794442,
            0.2860101, 0.3983414, -1.0018873,
        ],
        &[
            -1.8719549, 0.917632, 1.6234769, -1.5441828, -1.8610784, 0.9729874, 1.7910542,
            -1.729472, -1.3551774, -0.5299512, 1.6316538, -0.21868, -1.5699482, -0.6317925,
            1.7029454, -0.3311179, -1.7717079, -0.735576, 1.7151384, -0.4526044, -1.9271868,
            -0.827117, 1.6443783, -0.5691608,
        ],
        &[
            -1.8502529, 0.8142679, 1.590395, -1.5158491, -1.8449001, 0.9207056, 1.7597759,
            -1.7285249, -1.3330746, 0.6027062, -0.5654585, -0.0656442, -1.2477916, 0.6649919,
            -0.4877476, -0.2430505, -1.3447684, -0.6402505, 1.6264061, -0.1957709, -1.5696222,
            -0.7119648, 1.6959054, -0.3230755, -1.7681575, -0.8632605, 1.7074804, -0.4317064,
            -1.9345171, -0.9177501, 1.63461, -0.5660247,
        ],
    ];
    for (index, reference) in expected.into_iter().enumerate() {
        let v46 = index > 0;
        let edit = index == 2;
        let segmented = index != 1;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({"_class_name":"Ideogram4Transformer2DModel","in_channels":4,"num_layers":2,"attention_head_dim":12,"num_attention_heads":2,"intermediate_size":32,"adaln_dim":8,"llm_features_dim":10,"rope_theta":5000000,"mrope_section":[2,2,1],"norm_eps":1e-6});
        let model = if v46 {
            cfg["_class_name"] = json!("Ideogram46Transformer2DModel");
            cfg["ref_in_channels"] = json!(6);
            Ideogram::V46 {
                reference_tokens: if edit { 2 } else { 0 },
            }
        } else {
            Ideogram::V4
        };
        let l = if edit { 8 } else { 6 };
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(&dir, v46);
        let build = |image_tokens| {
            import_ideogram(
                &dir,
                IdeogramOptions {
                    model,
                    batch: 1,
                    text_tokens: 2,
                    image_tokens,
                    segmented,
                    token_time: edit,
                },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(build(0).is_err());
        let graph = build(4)?;
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let mut pos = vec![1, 1, 1, 2, 2, 2];
        if edit {
            pos.extend([5, 6, 4, 7, 2, 8]);
        }
        pos.extend([65536, 4, 1, 65536, 4, 2, 65536, 5, 1, 65536, 5, 2]);
        let time = if edit {
            Tensor::from_slice_f32(&[0.125, 0.25].repeat(4), &[1, 8])?
        } else {
            Tensor::from_slice_f32(&[0.25], &[1])?
        };
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "hidden_states",
            Tensor::from_slice_f32(&values(16), &[1, 4, 4])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(20), &[1, 2, 10])?,
        )
        .with_input("position_ids", Tensor::from_slice_i64(&pos, &[1, l, 3])?)
        .with_input("timestep", time);
        if segmented {
            req = req.with_input(
                "segment_ids",
                Tensor::from_slice_i64(&[0, 1].repeat(l as usize / 2), &[1, l])?,
            );
        }
        if edit {
            req = req.with_input(
                "reference_hidden_states",
                Tensor::from_slice_f32(&values(12), &[1, 2, 6])?,
            );
        }
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[1, l, 4]);
        for (i, (a, e)) in y.to_vec_f32()?.iter().zip(reference).enumerate() {
            assert!((a - e).abs() < 5e-5, "{index} {i}: {a} vs {e}");
        }
        if v46 {
            cfg["ref_in_channels"] = json!(7);
            write(root.path(), "transformer/config.json", cfg.clone());
            assert!(build(4).is_err());
            cfg["ref_in_channels"] = json!(6);
        }
        cfg["mrope_section"] = json!([1, 3, 2]);
        write(root.path(), "transformer/config.json", cfg);
        assert!(build(4).is_err());
    }
    Ok(())
}
