use super::{refiners::*, *};

fn snapshot(t: &mut TensorWriter<'_>, qk: bool) {
    t("x_pad_token", &[1, 24]);
    t("cap_pad_token", &[1, 24]);
    linear(t, "all_x_embedder.2-1", 8, 24);
    linear(t, "t_embedder.mlp.0", 256, 1024);
    linear(t, "t_embedder.mlp.2", 1024, 24);
    t("cap_embedder.0.weight", &[10]);
    linear(t, "cap_embedder.1", 10, 24);
    for n in [
        "context_refiner.0",
        "noise_refiner.0",
        "layers.0",
        "layers.1",
    ] {
        block(
            &mut |k, dims| {
                if qk || !(k.ends_with(".norm_q.weight") || k.ends_with(".norm_k.weight")) {
                    t(k, dims);
                }
            },
            n,
            n != "context_refiner.0",
        );
    }
    linear(t, "all_final_layer.2-1.linear", 24, 8);
    linear(t, "all_final_layer.2-1.adaLN_modulation.1", 24, 24);
}

// Diffusers 0fe91f0 CPU, single frame. Compare padded captions and an
// aligned batch with distinct times and unnormalized queries and keys.
#[test]
fn native_z_image_visible_alignment_tokens() -> Result<()> {
    for (batch, text_tokens, qk, dtype, reference) in [
        (
            1usize,
            3usize,
            true,
            "F32",
            &[
                -0.3135875, 1.3774104, -0.2972022, 0.9422541, -0.7580339, -0.9760749, -0.4668494,
                -1.0654912, 1.4305317, -1.4942646, 1.4182639, -1.263402, 1.3950684, -1.3900979,
                1.6833079, -1.1975621,
            ][..],
        ),
        (
            2,
            32,
            false,
            "BF16",
            &[
                -0.284265, 1.0552044, -0.2483749, 0.6739566, -0.6675513, -1.113668, -0.3923749,
                -1.1472601, 1.1471729, -1.2412393, 1.1444764, -1.037415, 1.3720138, -1.137784,
                1.5939525, -0.9725506, -0.3535621, -0.0370487, -0.3717653, -0.2749513, -0.4631673,
                -0.6736479, -0.5263129, -0.5366498, 1.6776751, -1.4301815, 1.833006, -1.5391688,
                2.2398298, -1.4852812, 2.3072052, -1.4602101,
            ][..],
        ),
    ] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({
            "_class_name":"ZImageTransformer2DModel","in_channels":2,"all_patch_size":[2],"all_f_patch_size":[1],
            "dim":24,"n_layers":2,"n_refiner_layers":1,"n_heads":3,"n_kv_heads":3,"norm_eps":1e-6,
            "cap_feat_dim":10,"qk_norm":qk,"rope_theta":256.0,"t_scale":1000.0,
            "axes_dims":[4,2,2],"axes_lens":[128,8,8]
        });
        write(root.path(), "transformer/config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            dtype,
            sample_weights,
            |t| snapshot(t, qk),
        );
        let build = |rows, columns| {
            import_z_image(
                &dir,
                FlowGeometry {
                    batch,
                    text_tokens,
                    rows,
                    columns,
                },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let model = build(1, 2)?;
        let aligned = build(4, 8)?;
        let weights = |m: &ComponentGraph| {
            m.graph
                .initializers()
                .values()
                .filter(|w| matches!(w, nxrt_ir::WeightRef::Unresolved { .. }))
                .count()
        };
        assert_eq!(weights(&model), weights(&aligned) + 1);
        let count = |op: &str| {
            model
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == op)
                .count()
        };
        assert_eq!(count("Attention"), 4);
        assert_eq!(count("Conv"), 1);
        let mut engine = package(root.path(), model.into_transformer()?)?;
        let b = batch as i64;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(batch * 16), &[b, 2, 2, 4])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(
                &values(batch * text_tokens * 10),
                &[b, text_tokens as i64, 10],
            )?,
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
        assert_eq!(y.len(), reference.len());
        for (i, (a, b)) in y.iter().zip(reference).enumerate() {
            assert!((a - b).abs() < 4e-5, "{dtype} index {i}: {a} vs {b}");
        }
        for (k, v) in [
            ("axes_lens", json!([33, 8, 8])),
            ("all_f_patch_size", json!([2])),
            ("all_patch_size", json!([2, 4])),
            ("siglip_feat_dim", json!(10)),
            ("cap_feat_dim", json!(11)),
            ("n_heads", json!(0)),
        ] {
            let mut changed = cfg.clone();
            changed[k] = v;
            write(&dir, "config.json", changed);
            assert!(build(1, 2).is_err(), "{k}");
        }
    }
    Ok(())
}
