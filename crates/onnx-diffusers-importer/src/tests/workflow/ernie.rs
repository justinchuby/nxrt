use super::*;

fn weights(dir: &Path, p: usize, text: usize) {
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
            layer("x_embedder.proj", &[24, 2, p, p], true);
            if text != 24 {
                layer("text_proj", &[24, text], false);
            }
            for i in 1..=2 {
                layer(&format!("time_embedding.linear_{i}"), &[24, 24], true);
            }
            layer("adaLN_modulation.1", &[144, 24], true);
            for i in 0..2 {
                let n = format!("layers.{i}");
                for key in ["sa", "mlp"] {
                    layer(&format!("{n}.adaLN_{key}_ln"), &[24], false);
                }
                for key in ["q", "k", "v", "out.0"] {
                    layer(&format!("{n}.self_attention.to_{key}"), &[24, 24], false);
                }
                for axis in ["q", "k"] {
                    layer(&format!("{n}.self_attention.norm_{axis}"), &[12], false);
                }
                for key in ["up", "gate"] {
                    layer(&format!("{n}.mlp.{key}_proj"), &[32, 24], false);
                }
                layer(&format!("{n}.mlp.linear_fc2"), &[24, 32], false);
            }
            layer("final_norm.linear", &[48, 24], true);
            layer("final_linear", &[3 * p * p, 24], true);
        },
    );
}

// Diffusers 0fe91f03 CPU. Different text lengths within a batch change
// both attention visibility and the first image rotary coordinate.
#[test]
fn ernie_length_dependent_positions_and_masked_padding() -> Result<()> {
    let mut comparisons = References::default();
    type Case = (usize, usize, usize, [i64; 2], &'static [f32]);
    let cases: [Case; 2] = [
        (
            2,
            10,
            4,
            [3, 1],
            &[
                -2.293449, -0.499388, -2.335449, -0.564756, 2.04522, 0.690129, 2.072249, 0.777031,
                -2.142644, -1.727798, -1.814282, -1.838649, -0.578574, 0.856956, -0.736958,
                0.977222, 2.573566, 0.017871, 2.73116, 0.002338, -1.495031, -1.75184, -1.626656,
                -1.712018, -3.183398, -0.985908, -2.86082, -0.868283, 2.169776, 2.059059, 1.882124,
                1.905076, -1.826232, -2.099936, -1.773684, -2.075101, -1.108293, 1.244057,
                -1.023116, 0.881654, 2.778883, 0.4205, 2.496155, 0.563993, -1.755051, -1.808214,
                -1.763388, -1.865966,
            ],
        ),
        (
            1,
            24,
            3,
            [0, 2],
            &[
                -1.626469, -1.65239, -1.676483, -1.6984, -1.717898, -1.734735, -1.703077,
                -1.720142, -1.734598, -1.746206, -1.754499, -1.759427, 3.072065, 3.097882,
                3.117666, 3.130754, 3.136684, 3.135165, -1.861249, -1.838603, -1.855916, -1.870157,
                -1.882588, -1.891944, -1.845582, -1.801904, -1.803395, -1.80296, -1.799053,
                -1.793081, 2.844387, 3.185809, 3.190164, 3.187787, 3.180192, 3.166043,
            ],
        ),
    ];
    for (patch, text, width, lengths, expected) in cases {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({"_class_name":"ErnieImageTransformer2DModel","hidden_size":24,"num_attention_heads":2,"num_layers":2,"ffn_hidden_size":32,"in_channels":2,"out_channels":3,"patch_size":patch,"text_in_dim":text,"rope_theta":256,"rope_axes_dim":[4,4,4],"eps":1e-6,"qk_layernorm":true});
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(&dir, patch, text);
        let build = |text_tokens| {
            import_ernie_image(
                &dir,
                FlowGeometry {
                    batch: 2,
                    text_tokens,
                    rows: 2 / patch,
                    columns: width / patch,
                },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(build(0).is_err());
        let mut engine = package(root.path(), build(3)?.into_transformer()?)?;
        let mut caption = values(6 * text);
        for perturb in [false, true] {
            if perturb {
                for (row, length) in caption.chunks_exact_mut(3 * text).zip(lengths) {
                    row[length as usize * text..].fill(7.5);
                }
            }
            let req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input(
                "hidden_states",
                Tensor::from_slice_f32(&values(8 * width), &[2, 2, 2, width as i64])?,
            )
            .with_input(
                "text_bth",
                Tensor::from_slice_f32(&caption, &[2, 3, text as i64])?,
            )
            .with_input("text_lens", Tensor::from_slice_i64(&lengths, &[2])?)
            .with_input("timestep", Tensor::from_slice_f32(&[5.5, 2.75], &[2])?);
            let result = engine.run_pipeline_outputs(req)?;
            let y = result.aggregate("noise_pred").unwrap();
            assert_eq!(y.shape(), &[2, 3, 2, width as i64]);
            comparisons.compare(
                &y.to_vec_f32()?,
                expected,
                5e-5,
                format_args!("{patch} {perturb}"),
            );
        }
        cfg["out_channels"] = json!(4);
        write(root.path(), "transformer/config.json", cfg.clone());
        assert!(build(3).is_err());
        cfg["out_channels"] = json!(3);
        cfg["rope_axes_dim"] = json!([4, 2, 4]);
        write(root.path(), "transformer/config.json", cfg);
        assert!(build(3).is_err());
    }
    comparisons.finish()
}
