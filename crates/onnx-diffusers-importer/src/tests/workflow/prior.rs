use super::*;

fn weights(dir: &Path, norm: bool) {
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |tensor| {
            tensor("positional_embedding", &[1, 8, 16]);
            tensor("prd_embedding", &[1, 1, 16]);
            tensor("clip_mean", &[1, 12]);
            tensor("clip_std", &[1, 12]);
            let mut layer = |k: &str, s: &[usize]| {
                tensor(&format!("{k}.weight"), s);
                tensor(&format!("{k}.bias"), &s[..1]);
            };
            if norm {
                layer("norm_in", &[16]);
                layer("embedding_proj_norm", &[10]);
            }
            layer("time_embedding.linear_1", &[24, 16]);
            layer("time_embedding.linear_2", &[16, 24]);
            layer("proj_in", &[16, 12]);
            layer("embedding_proj", &[16, 10]);
            layer("encoder_hidden_states_proj", &[16, 12]);
            for i in 0..2 {
                let n = format!("transformer_blocks.{i}");
                for key in ["norm1", "norm3"] {
                    layer(&format!("{n}.{key}"), &[16]);
                }
                for k in ["q", "k", "v", "out.0"] {
                    layer(&format!("{n}.attn1.to_{k}"), &[16, 16]);
                }
                layer(&format!("{n}.ff.net.0.proj"), &[64, 16]);
                layer(&format!("{n}.ff.net.2"), &[16, 64]);
            }
            layer("norm_out", &[16]);
            layer("proj_to_clip_embeddings", &[12, 16]);
        },
    );
}

// Diffusers 0fe91f03 CPU forward and post_process_latents on the prediction.
// The second row has a gap inside its caption. Two layers exercise causal
// visibility even though only the final prediction token is returned.
#[test]
fn embedding_prior_visibility_and_normalization() -> Result<()> {
    let mut comparisons = References::default();
    let cases: [(bool, bool, [[f32; 24]; 2]); 4] = [
        (
            true,
            false,
            [
                [
                    -0.009931, -0.372463, -0.308776, -0.123075, 0.051341, 0.525186, -0.096063,
                    -0.206489, -0.143619, -0.351472, -0.197529, 0.102453, -0.012205, -0.370723,
                    -0.308154, -0.122232, 0.051485, 0.523916, -0.099687, -0.206518, -0.143301,
                    -0.350934, -0.196079, 0.101769,
                ],
                [
                    -0.280629, -0.238361, -0.21875, -0.191346, -0.153041, -0.272709, -0.069734,
                    -0.017331, -0.004321, 0.054918, 0.055941, 0.052895, -0.280487, -0.238415,
                    -0.21875, -0.19132, -0.153032, -0.272351, -0.068828, -0.017324, -0.004381,
                    0.054833, 0.05576, 0.052959,
                ],
            ],
        ),
        (
            true,
            true,
            [
                [
                    -0.0272, -0.300061, -0.31052, -0.171245, -0.03663, 0.410307, 0.022202,
                    -0.078601, -0.128739, -0.383019, -0.278946, -0.002438, -0.026921, -0.29992,
                    -0.31051, -0.171802, -0.037108, 0.410131, 0.023288, -0.077746, -0.128747,
                    -0.383593, -0.27947, -0.004416,
                ],
                [
                    -0.27955, -0.240623, -0.21875, -0.192851, -0.158539, -0.240399, -0.0993,
                    -0.045306, -0.007111, 0.059847, 0.066118, 0.062729, -0.279567, -0.240628,
                    -0.21875, -0.192869, -0.158569, -0.240349, -0.099572, -0.045493, -0.00711,
                    0.059936, 0.066184, 0.062914,
                ],
            ],
        ),
        (
            false,
            false,
            [
                [
                    -0.009798, -0.371795, -0.308843, -0.123302, 0.04975, 0.523935, -0.09372,
                    -0.205376, -0.143373, -0.351386, -0.198383, 0.099732, -0.012843, -0.370353,
                    -0.308215, -0.122417, 0.051068, 0.523613, -0.09865, -0.205657, -0.143206,
                    -0.350963, -0.196575, 0.10114,
                ],
                [
                    -0.280638, -0.238381, -0.21875, -0.191353, -0.153141, -0.272357, -0.07032,
                    -0.017574, -0.004368, 0.054904, 0.056048, 0.05315, -0.280447, -0.238426,
                    -0.21875, -0.191326, -0.153058, -0.272266, -0.069088, -0.017513, -0.004399,
                    0.054838, 0.055822, 0.053018,
                ],
            ],
        ),
        (
            false,
            true,
            [
                [
                    -0.026466, -0.300317, -0.310556, -0.171652, -0.036589, 0.410692, 0.022591,
                    -0.078533, -0.128752, -0.383402, -0.2794, -0.002168, -0.026336, -0.30006,
                    -0.310578, -0.172013, -0.037253, 0.410219, 0.023692, -0.077716, -0.128748,
                    -0.383738, -0.279814, -0.00414,
                ],
                [
                    -0.279596, -0.240615, -0.21875, -0.192864, -0.158537, -0.240507, -0.099398,
                    -0.045321, -0.007109, 0.059907, 0.066175, 0.062703, -0.279604, -0.240623,
                    -0.21875, -0.192875, -0.158578, -0.240374, -0.099673, -0.0455, -0.00711,
                    0.059959, 0.066227, 0.062888,
                ],
            ],
        ),
    ];
    for (masked, normalized, reference) in cases {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let norm = normalized.then_some("layer");
        let mut cfg = json!({"_class_name":"PriorTransformer","num_attention_heads":2,"attention_head_dim":8,"num_layers":2,"embedding_dim":12,"num_embeddings":4,"additional_embeddings":4,"dropout":0.0,"time_embed_act_fn":"silu","norm_in_type":norm,"embedding_proj_norm_type":norm,"encoder_hid_proj_type":"linear","added_emb_type":"prd","time_embed_dim":24,"embedding_proj_dim":10,"clip_embed_dim":12});
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(&dir, normalized);
        let build = |batch| {
            import_prior(
                &dir,
                PriorOptions { batch, masked },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(build(0).is_err());
        let mut engine = package(root.path(), build(2)?.into_transformer()?)?;
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "hidden_states",
            Tensor::from_slice_f32(&values(24), &[2, 12])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[3.7, 1.2], &[2])?)
        .with_input(
            "proj_embedding",
            Tensor::from_slice_f32(&values(20), &[2, 10])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(96), &[2, 4, 12])?,
        );
        if masked {
            req = req.with_input(
                "attention_mask",
                Tensor::from_slice_i64(&[1, 1, 0, 0, 1, 0, 1, 1], &[2, 4])?,
            );
        }
        let outputs = engine.run_pipeline_outputs(req)?;
        for (name, expected) in ["predicted_image_embedding", "post_processed_prediction"]
            .into_iter()
            .zip(reference)
        {
            let y = outputs.aggregate(name).unwrap();
            assert_eq!(y.shape(), &[2, 12]);
            comparisons.compare(
                &y.to_vec_f32()?,
                &expected,
                5e-6,
                format_args!("{masked} {normalized} {name}"),
            );
        }
        cfg["clip_embed_dim"] = json!(13);
        write(root.path(), "transformer/config.json", cfg.clone());
        assert!(build(2).is_err());
        cfg["clip_embed_dim"] = json!(12);
        cfg["added_emb_type"] = json!(null);
        write(root.path(), "transformer/config.json", cfg);
        assert!(build(2).is_err());
    }
    comparisons.finish()
}
