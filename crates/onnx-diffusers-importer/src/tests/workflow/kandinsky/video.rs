use super::*;

fn video_weights(t: &mut TensorWriter<'_>, channels: usize) {
    linear(t, "time_embeddings.in_layer", 16, 12);
    linear(t, "time_embeddings.out_layer", 12, 12);
    embedding(t, "text_embeddings", 10, 16);
    embedding(t, "pooled_text_embeddings", 6, 12);
    linear(t, "visual_embeddings.in_layer", 4 * channels, 16);
    for (kind, count, params) in [("text", 1, 6), ("visual", 2, 9)] {
        for i in 0..count {
            let n = format!("{kind}_transformer_blocks.{i}");
            linear(
                t,
                &format!("{n}.{kind}_modulation.out_layer"),
                12,
                16 * params,
            );
            attention(t, &format!("{n}.self_attention"), 16, 16);
            if kind == "visual" {
                attention(t, &format!("{n}.cross_attention"), 16, 16);
            }
            t(&format!("{n}.feed_forward.in_layer.weight"), &[24, 16]);
            t(&format!("{n}.feed_forward.out_layer.weight"), &[16, 24]);
        }
    }
    head(t, "out_layer", 16, 12, 8);
}

// Diffusers 0fe91f03 CPU, contiguous positions with non-unit temporal
// and column scales. Fixture weights are exactly representable in BF16.
#[test]
fn video_with_and_without_visual_conditioning() -> Result<()> {
    let references: [&[f32]; 3] = [
        &[
            1.439754, 0.173445, -0.91318, 0.585064, 1.379838, -0.091874, -0.855671, 0.4838,
            -1.588248, 0.498469, -1.04713, 0.669041, -1.507963, 0.698656, -1.100818, 0.825097,
            1.145354, -0.417644, -0.58399, 0.44165, 1.436211, 0.111691, -0.90755, 0.566603,
            -1.667361, 0.280393, -0.822165, 1.199274, -1.578118, 0.557345, -1.06772, 0.710303,
        ],
        &[
            1.287583, 0.029675, -0.561703, 0.054605, 0.426926, 0.404889, -0.408644, -0.028401,
            -1.55814, 0.400046, -0.906599, 1.155955, -0.839637, -1.280753, -0.241102, 1.124328,
            1.318162, -0.042241, -0.573665, 0.101259, 0.668632, 0.620609, -1.797507, 0.979594,
            -1.615945, 0.509387, -0.96047, 1.19028, -0.983694, 0.282288, -0.478321, -1.313785,
        ],
        &[
            1.506767, 0.167815, -1.231991, 0.352055, 1.264084, 0.164617, -0.780029, 0.561556,
            1.234352, -0.095661, -0.734385, 0.496741, 1.088396, -0.388014, -0.605231, 0.336815,
            -1.386273, 0.792419, -1.011754, 0.29824, -1.666805, 0.122817, -0.873782, 0.950454,
            -1.643484, 0.355334, -0.969579, 1.154178, -1.481728, 0.49398, -0.972099, 1.297387,
            0.946527, -0.630265, -0.365299, 0.278398, 1.363482, -0.340963, -0.818787, 0.415348,
            1.365241, 0.01101, -0.803579, 0.571966, 1.163399, -0.09154, -0.575656, 0.610825,
            -1.299638, 0.45738, -0.874172, 1.207841, -1.590473, 0.650389, -0.747436, 0.617893,
            -1.680315, 0.391487, -1.011322, 0.682226, -1.642729, 0.167633, -0.908262, 1.009183,
        ],
    ];
    for (case, expected) in references.into_iter().enumerate() {
        let cond = case == 1;
        let batch = if case == 2 { 2 } else { 1 };
        let b = batch as i64;
        let patch = if case == 2 { [2, 1, 2] } else { [1, 2, 2] };
        let channels = if cond { 5 } else { 2 };
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let cfg = json!({"_class_name":"Kandinsky5Transformer3DModel","in_visual_dim":2,"out_visual_dim":2,"in_text_dim":10,"in_text_dim2":6,"time_dim":12,"patch_size":patch,"model_dim":16,"ff_dim":24,"num_text_blocks":1,"num_visual_blocks":2,"axes_dims":[2,2,4],"visual_cond":cond,"attention_type":"regular","attention_P":null});
        write(&dir, "config.json", cfg.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            ["F32", "BF16", "F16"][case],
            distinct_weights,
            |t| video_weights(t, channels),
        );
        let build = |scale_factor| {
            Kandinsky5 {
                batch,
                extent: [2, 2, 4],
                text_tokens: 3,
                scale_factor,
            }
            .import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let scales = [1.5, 1., 2.];
        let graph = build(scales)?;
        let nodes = graph.graph.nodes();
        assert_eq!(
            nodes.values().filter(|n| n.op_type == "Attention").count(),
            5
        );
        assert_eq!(
            nodes
                .values()
                .filter(|n| n.op_type == "Cast"
                    && matches!(n.attr("to"), Some(nxrt_ir::Attribute::Int(16))))
                .count(),
            6
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(
                &values(16 * channels * batch),
                &[b, 2, 2, 4, channels as i64],
            )?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(30 * batch), &[b, 3, 10])?,
        )
        .with_input(
            "pooled_projections",
            Tensor::from_slice_f32(&values(6 * batch), &[b, 6])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[250., 125.][..batch], &[b])?,
        );
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[b, 2, 2, 4, 2]);
        assert_eq!(expected.len(), 32 * batch);
        for (i, (a, e)) in y.to_vec_f32()?.iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 5e-5, "{case} {i}: {a} vs {e}");
        }
        assert!(build([1., 0., 1.]).is_err());
        for (key, v) in [
            ("attention_type", json!("sparse")),
            ("attention_local", json!(true)),
            ("visual_cond", json!(!cond)),
            ("axes_dims", json!([2, 2, 6])),
        ] {
            let mut bad = cfg.clone();
            bad[key] = v;
            write(&dir, "config.json", bad);
            assert!(build(scales).is_err(), "{key}");
        }
    }
    Ok(())
}
