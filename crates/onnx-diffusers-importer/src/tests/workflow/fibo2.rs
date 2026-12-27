use super::*;

type TensorWriter<'a> = dyn FnMut(&str, &[usize]) + 'a;
fn attention(t: &mut TensorWriter<'_>, name: &str, kv: usize) {
    for (k, w) in [("to_q", 24), ("to_k", kv), ("to_v", kv), ("to_out.0", 24)] {
        t(&format!("{name}.{k}.weight"), &[24, w]);
    }
    for k in ["q", "k"] {
        t(&format!("{name}.norm_{k}.weight"), &[8]);
    }
}
fn ff(t: &mut TensorWriter<'_>, name: &str) {
    for (k, shape) in [(1, [64, 24]), (2, [24, 64]), (3, [64, 24])] {
        t(&format!("{name}.w{k}.weight"), &shape);
    }
}
fn linear(t: &mut TensorWriter<'_>, name: &str, i: usize, o: usize) {
    t(&format!("{name}.weight"), &[o, i]);
    t(&format!("{name}.bias"), &[o]);
}
fn snapshot(t: &mut TensorWriter<'_>) {
    linear(t, "x_embedder", 8, 24);
    linear(t, "t_embedder.mlp.0", 256, 1024);
    linear(t, "t_embedder.mlp.2", 1024, 24);
    t("perceiver.latent_queries", &[3, 24]);
    t("perceiver.norm_out.weight", &[24]);
    for k in ["cross_attn", "self_attn", "ffn"] {
        t(&format!("perceiver.layers.0.{k}_norm.weight"), &[24]);
    }
    attention(t, "perceiver.layers.0.cross_attention", 10);
    attention(t, "perceiver.layers.0.self_attention", 24);
    ff(t, "perceiver.layers.0.ffn");
    for n in ["noise_refiner.0", "layers.0", "layers.1"] {
        attention(t, &format!("{n}.attention"), 24);
        ff(t, &format!("{n}.feed_forward"));
        for k in [
            "attention_norm1",
            "attention_norm2",
            "ffn_norm1",
            "ffn_norm2",
        ] {
            t(&format!("{n}.{k}.weight"), &[24]);
        }
        linear(t, &format!("{n}.adaLN_modulation.0"), 24, 96);
    }
    attention(t, "layers.1.cross_attention", 10);
    t("layers.1.cross_attn_gate", &[1]);
    t("layers.1.cross_attn_norm1.weight", &[24]);
    t("layers.1.cross_attn_norm2.weight", &[24]);
    linear(t, "final_layer.linear", 24, 8);
    linear(t, "final_layer.adaLN_modulation.1", 24, 24);
}

// Diffusers 0fe91f0 CPU. The edit uses unequal caption lengths (three and one
// active queries) and a context plane half as wide as the target.
#[test]
fn native_fibo2_resampling_and_editing() -> Result<()> {
    for (batch, dtype, reference) in [
        (
            1usize,
            "F32",
            &[
                -0.3759901, 0.7914419, -0.3435035, 0.8779866, -0.3308988, -1.2918713, -0.3669006,
                -1.1584511, -0.9920853, 1.6172402, -0.8103862, 1.5250937, 0.4355685, -1.1434904,
                0.4674941, -1.0720742,
            ][..],
        ),
        (
            2,
            "BF16",
            &[
                -0.3128196, 0.9941434, -0.2562159, 1.0815984, -0.2955945, -1.4402269, -0.3825623,
                -1.2511759, -0.9920586, 1.7634561, -0.7614679, 1.6652008, 0.3047599, -1.2606251,
                0.2996776, -1.1433678, -1.7201071, 1.1893368, -1.6249149, 0.8483619, 0.8372179,
                -1.518499, 0.3518786, -0.9375925, -1.2040919, 1.240009, -1.0573318, 1.0331078,
                0.2996488, -1.6795075, 0.6994095, -1.2537235,
            ][..],
        ),
    ] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({
            "_class_name":"BriaFibo2Transformer2DModel","in_channels":2,"patch_size":2,
            "dim":24,"n_layers":2,"n_refiner_layers":1,"n_heads":3,"norm_eps":1e-5,
            "cap_feat_dim":10,"injection_layer_ids":[1],"perceiver_num_layers":1,
            "min_num_gist_tokens":1,"max_num_gist_tokens":3,"gist_step":1,
            "gist_min_text_len":1,"gist_max_text_len":3,"rope_theta":256.0,"t_scale":1000.0,
            "axes_dims":[4,2,2],"axes_lens":[16,8,8]
        });
        write(root.path(), "transformer/config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            dtype,
            |name, n| {
                let mut w = distinct_weights(name, n);
                if name.starts_with("t_embedder") {
                    for x in &mut w {
                        *x *= 0.125;
                    }
                }
                w
            },
            snapshot,
        );
        let build = |contexts: &[[usize; 2]]| {
            import_fibo2(
                &dir,
                FlowGeometry {
                    batch,
                    text_tokens: 3,
                    rows: 1,
                    columns: 2,
                },
                contexts,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let contexts = &[[1, 1]][..batch - 1];
        let model = build(contexts)?;
        let count = |op: &str| {
            model
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == op)
                .count()
        };
        assert_eq!(count("Attention"), 6);
        assert_eq!(count("Conv"), 1 + contexts.len());
        // Reference and target projections must use exactly the same weight view.
        {
            let mut kernels = model
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Conv")
                .map(|n| n.inputs()[1].unwrap());
            let first = kernels.next().unwrap();
            assert!(kernels.all(|k| k == first));
        }
        let mut engine = package(root.path(), model.into_transformer()?)?;
        let b = batch as i64;
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(batch * 16), &[b, 2, 2, 4])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(batch * 60), &[b, 2, 3, 10])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(&[1., 1., 1., 1., 0., 0.][..batch * 3], &[b, 3])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[0.431, 0.731][..batch], &[b])?,
        );
        if batch == 2 {
            req = req.with_input(
                "context_latents_0",
                Tensor::from_slice_f32(&values(16), &[2, 2, 2, 2])?,
            );
        }
        let y = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(y.len(), reference.len());
        for (i, (a, b)) in y.iter().zip(reference).enumerate() {
            assert!((a - b).abs() < 4e-5, "{dtype} index {i}: {a} vs {b}");
        }
        assert!(build(&[[0, 1]]).is_err());
        for (k, v) in [
            ("axes_lens", json!([4, 8, 8])),
            ("injection_layer_ids", json!([1, 1])),
            ("gist_step", json!(0)),
            ("gist_max_text_len", json!(1)),
            ("cap_feat_dim", json!(11)),
        ] {
            let mut changed = cfg.clone();
            changed[k] = v;
            write(&dir, "config.json", changed);
            assert!(build(contexts).is_err(), "{k}");
        }
    }
    Ok(())
}
