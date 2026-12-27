use super::{
    refiners::{TensorWriter, linear},
    *,
};

fn snapshot(t: &mut TensorWriter<'_>, kv: usize) {
    linear(t, "x_embedder", 8, 24);
    linear(t, "time_caption_embed.timestep_embedder.linear_1", 256, 24);
    linear(t, "time_caption_embed.timestep_embedder.linear_2", 24, 24);
    t("time_caption_embed.caption_embedder.0.weight", &[10]);
    linear(t, "time_caption_embed.caption_embedder.1", 10, 24);
    for n in [
        "noise_refiner.0",
        "context_refiner.0",
        "layers.0",
        "layers.1",
    ] {
        for (k, w) in [
            ("to_q", 24),
            ("to_k", kv * 8),
            ("to_v", kv * 8),
            ("to_out.0", 24),
        ] {
            t(&format!("{n}.attn.{k}.weight"), &[w, 24]);
        }
        for k in ["norm_q", "norm_k"] {
            t(&format!("{n}.attn.{k}.weight"), &[8]);
        }
        for (k, shape) in [(1, [64, 24]), (2, [24, 64]), (3, [64, 24])] {
            t(&format!("{n}.feed_forward.linear_{k}.weight"), &shape);
        }
        if n == "context_refiner.0" {
            t(&format!("{n}.norm1.weight"), &[24]);
        } else {
            linear(t, &format!("{n}.norm1.linear"), 24, 96);
            t(&format!("{n}.norm1.norm.weight"), &[24]);
        }
        for k in ["ffn_norm1", "norm2", "ffn_norm2"] {
            t(&format!("{n}.{k}.weight"), &[24]);
        }
    }
    linear(t, "norm_out.linear_1", 24, 24);
    linear(t, "norm_out.linear_2", 24, 4);
}

// Diffusers 0fe91f0 CPU. The grouped case uses three query heads per
// KV head and caption lengths three and one in the same rectangular batch.
#[test]
fn native_lumina2_grouped_caption_offsets() -> Result<()> {
    for (batch, kv, dtype, reference) in [
        (
            1usize,
            3usize,
            "F32",
            &[
                -1.2238274, 0.1018091, -1.0804982, 0.1052356, -0.9143195, 0.1067613, 0.3899689,
                -0.8641602, 0.2624797, -0.829177, 0.118681, -0.7805567, -1.1665514, 0.0882725,
                -1.3792807, 0.8902879, -1.3716826, 0.7317713, 1.0194607, -0.6038973, 0.568679,
                -1.1636591, 0.7103972, -0.9861808,
            ][..],
        ),
        (
            2,
            1,
            "BF16",
            &[
                -1.2623918, 0.1264631, -1.1254036, 0.1270754, -0.968057, 0.1282206, 0.4604999,
                -0.8596779, 0.342644, -0.8238461, 0.2073227, -0.7779839, -1.2918246, 0.1842245,
                -1.5597554, 0.9470298, -1.5733976, 0.8351543, 1.2003238, -0.6578871, 0.7780322,
                -1.2682828, 0.9410094, -1.1030567, -1.0977638, 0.540867, -1.3070376, -0.0136887,
                -1.5418776, 0.8204507, 0.6849967, -0.9986961, 1.3847556, -0.6000264, 0.9155202,
                -1.1320171, -1.0153016, 0.0320004, -0.8710926, 0.0020562, -0.9341735, 0.6535911,
                0.395018, -0.6770371, 0.2739934, -0.6361228, -0.1247623, -0.8830081,
            ][..],
        ),
    ] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({
            "_class_name":"Lumina2Transformer2DModel","in_channels":2,"out_channels":1,"patch_size":2,
            "hidden_size":24,"num_layers":2,"num_refiner_layers":1,"num_attention_heads":3,
            "num_kv_heads":kv,"norm_eps":1e-6,"sample_size":8,"multiple_of":16,
            "ffn_dim_multiplier":0.65,"cap_feat_dim":10,"scaling_factor":1.0,
            "axes_dim_rope":[4,2,2],"axes_lens":[32,8,8]
        });
        write(root.path(), "transformer/config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            dtype,
            distinct_weights,
            |t| snapshot(t, kv),
        );
        let build = || {
            import_lumina2(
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
        assert_eq!(count("Tile"), 0);
        for node in model
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Attention")
        {
            for (id, heads) in node.input_values().zip([3, kv, kv]) {
                assert_eq!(model.graph.value(id).shape()[1].as_static(), Some(heads));
            }
        }
        let mut engine = package(root.path(), model.into_transformer()?)?;
        let b = batch as i64;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(batch * 48), &[b, 2, 4, 6])?,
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
            ("axes_lens", json!([3, 8, 8])),
            ("num_kv_heads", json!(2)),
            ("multiple_of", json!(0)),
            ("ffn_dim_multiplier", json!(2)),
            ("cap_feat_dim", json!(11)),
            ("num_attention_heads", json!(0)),
        ] {
            let mut changed = cfg.clone();
            changed[k] = v;
            write(&dir, "config.json", changed);
            assert!(build().is_err(), "{k}");
        }
    }
    Ok(())
}
