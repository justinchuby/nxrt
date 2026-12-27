use super::*;

// Shapes and CPU predictions from Diffusers 0fe91f03. Distinguish every
// projection and scale the fixed-width ByT5 network to bound activations.
#[derive(Clone, Copy)]
enum Fixture {
    Video,
    Framepack,
    V15,
    Spatial,
    Volume,
}
fn weights(dir: &Path, kind: Fixture) {
    use Fixture::*;
    let v15 = matches!(kind, V15);
    let packed = matches!(kind, Framepack);

    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        |key, n| {
            let mut x = distinct_weights(key, n);
            if key.starts_with("context_embedder_2.") {
                for v in &mut x {
                    *v *= 0.0625;
                }
            }
            x
        },
        |tensor| {
            let mut layer = |name: &str, shape: &[usize], bias: bool| {
                tensor(&format!("{name}.weight"), shape);
                if bias {
                    tensor(&format!("{name}.bias"), &shape[..1]);
                }
            };
            let kernel: &[usize] = match kind {
                Spatial => &[16, 2, 1, 4],
                Volume => &[16, 2, 2, 1, 2],
                _ => &[16, 2, 1, 2, 2],
            };
            layer("x_embedder.proj", kernel, true);
            layer(
                "context_embedder.time_text_embed.timestep_embedder.linear_1",
                &[16, 256],
                true,
            );
            layer(
                "context_embedder.time_text_embed.timestep_embedder.linear_2",
                &[16, 16],
                true,
            );
            layer(
                "context_embedder.time_text_embed.text_embedder.linear_1",
                &[16, 10],
                true,
            );
            layer(
                "context_embedder.time_text_embed.text_embedder.linear_2",
                &[16, 16],
                true,
            );
            layer("context_embedder.proj_in", &[16, 10], true);
            layer(
                "context_embedder.token_refiner.refiner_blocks.0.norm1",
                &[16],
                true,
            );
            layer(
                "context_embedder.token_refiner.refiner_blocks.0.attn.to_q",
                &[16, 16],
                true,
            );
            layer(
                "context_embedder.token_refiner.refiner_blocks.0.attn.to_k",
                &[16, 16],
                true,
            );
            layer(
                "context_embedder.token_refiner.refiner_blocks.0.attn.to_v",
                &[16, 16],
                true,
            );
            layer(
                "context_embedder.token_refiner.refiner_blocks.0.attn.to_out.0",
                &[16, 16],
                true,
            );
            layer(
                "context_embedder.token_refiner.refiner_blocks.0.norm2",
                &[16],
                true,
            );
            layer(
                "context_embedder.token_refiner.refiner_blocks.0.ff.net.0.proj",
                &[64, 16],
                true,
            );
            layer(
                "context_embedder.token_refiner.refiner_blocks.0.ff.net.2",
                &[16, 64],
                true,
            );
            layer(
                "context_embedder.token_refiner.refiner_blocks.0.norm_out.linear",
                &[32, 16],
                true,
            );
            layer("transformer_blocks.0.norm1.linear", &[96, 16], true);
            layer("transformer_blocks.0.norm1_context.linear", &[96, 16], true);
            layer("transformer_blocks.0.attn.norm_q", &[8], false);
            layer("transformer_blocks.0.attn.norm_k", &[8], false);
            layer("transformer_blocks.0.attn.to_q", &[16, 16], true);
            layer("transformer_blocks.0.attn.to_k", &[16, 16], true);
            layer("transformer_blocks.0.attn.to_v", &[16, 16], true);
            layer("transformer_blocks.0.attn.add_k_proj", &[16, 16], true);
            layer("transformer_blocks.0.attn.add_v_proj", &[16, 16], true);
            layer("transformer_blocks.0.attn.add_q_proj", &[16, 16], true);
            layer("transformer_blocks.0.attn.to_out.0", &[16, 16], true);
            layer("transformer_blocks.0.attn.to_add_out", &[16, 16], true);
            layer("transformer_blocks.0.attn.norm_added_q", &[8], false);
            layer("transformer_blocks.0.attn.norm_added_k", &[8], false);
            layer("transformer_blocks.0.ff.net.0.proj", &[64, 16], true);
            layer("transformer_blocks.0.ff.net.2", &[16, 64], true);
            layer(
                "transformer_blocks.0.ff_context.net.0.proj",
                &[64, 16],
                true,
            );
            layer("transformer_blocks.0.ff_context.net.2", &[16, 64], true);
            layer("norm_out.linear", &[32, 16], true);
            layer("proj_out", &[8, 16], true);
            if packed {
                layer("image_projection.up", &[48, 6], true);
                layer("image_projection.down", &[16, 48], true);
                layer("clean_x_embedder.proj", &[16, 2, 1, 2, 2], true);
                layer("clean_x_embedder.proj_2x", &[16, 2, 2, 4, 4], true);
                layer("clean_x_embedder.proj_4x", &[16, 2, 4, 8, 8], true);
            }
            if v15 {
                layer("image_embedder.norm_in", &[6], true);
                layer("image_embedder.linear_1", &[6, 6], true);
                layer("image_embedder.linear_2", &[16, 6], true);
                layer("image_embedder.norm_out", &[16], true);
                layer("cond_type_embed", &[3, 16], false);
            }
            if matches!(kind, V15 | Volume) {
                layer("context_embedder_2.norm", &[8], true);
                layer("context_embedder_2.linear_1", &[2048, 8], true);
                layer("context_embedder_2.linear_2", &[2048, 2048], true);
                layer("context_embedder_2.linear_3", &[16, 2048], true);
            }
            let stem = match kind {
                V15 => "time_embed",
                Spatial | Volume => "time_guidance_embed",
                Video | Framepack => "time_text_embed",
            };
            let mut time = |name: &str| {
                layer(&format!("{stem}.{name}.linear_1"), &[16, 256], true);
                layer(&format!("{stem}.{name}.linear_2"), &[16, 16], true);
            };
            time("timestep_embedder");
            if !v15 {
                time("guidance_embedder");
            }
            if matches!(kind, V15 | Volume) {
                time("timestep_embedder_r");
            }
            if matches!(kind, Video | Framepack) {
                layer("time_text_embed.text_embedder.linear_1", &[16, 8], true);
                layer("time_text_embed.text_embedder.linear_2", &[16, 16], true);
            }
            if !v15 {
                layer("single_transformer_blocks.0.attn.norm_q", &[8], false);
                layer("single_transformer_blocks.0.attn.norm_k", &[8], false);
                layer("single_transformer_blocks.0.attn.to_q", &[16, 16], true);
                layer("single_transformer_blocks.0.attn.to_k", &[16, 16], true);
                layer("single_transformer_blocks.0.attn.to_v", &[16, 16], true);
                layer("single_transformer_blocks.0.norm.linear", &[48, 16], true);
                layer("single_transformer_blocks.0.proj_mlp", &[64, 16], true);
                layer("single_transformer_blocks.0.proj_out", &[16, 80], true);
            }
        },
    );
}
#[test]
fn hunyuan_joint_video_image_mask_and_packed_history() -> Result<()> {
    let references = [
        [
            -0.207058, -0.583094, -0.14605, -1.039039, -0.643467, -0.414307, -0.552617, -0.531213,
            -0.221368, -1.153695, -0.231316, -1.126114, -0.501289, -0.518144, -0.456273, -0.56253,
            -0.332474, -1.027344, -0.286872, -0.834392, -0.388127, -0.474556, -0.48581, -0.461124,
            -0.204875, -1.15698, -0.209495, -1.168392, -0.432873, -0.487601, -0.521597, -0.504726,
            0.581641, 0.444552, 0.480299, 0.806994, -0.937677, -0.516241, -0.806053, -0.731548,
            0.584348, 0.723467, 0.575172, 0.755376, -0.80374, -0.778287, -0.831817, -0.830164,
            0.537443, 0.611138, 0.562384, 0.564379, -0.984145, -0.866252, -1.005005, -0.726643,
            0.557822, 0.772117, 0.582792, 0.704069, -0.829882, -0.812787, -0.773514, -0.751762,
        ],
        [
            -0.509448, -0.306968, -0.378326, -0.712353, -0.811509, 0.414269, -0.768504, 0.255055,
            -0.447278, -0.839175, -0.459429, -0.820199, -0.681124, 0.301486, -0.661369, 0.2779,
            -0.575469, -0.77703, -0.559192, -0.555658, -0.596531, 0.343511, -0.683855, 0.379578,
            -0.430827, -0.824841, -0.433226, -0.850922, -0.644003, 0.319187, -0.695198, 0.308352,
            0.682802, 0.354288, 0.628996, 0.684099, -1.024249, -0.37299, -0.910961, -0.64822,
            0.688026, 0.670831, 0.686077, 0.685317, -0.991047, -0.716809, -0.998498, -0.76492,
            0.681415, 0.567806, 0.691474, 0.480521, -1.13097, -0.803089, -1.10732, -0.620774,
            0.672611, 0.672565, 0.687385, 0.668064, -0.962138, -0.727264, -0.978328, -0.698091,
        ],
        [
            -0.524588, -0.177268, -0.385534, -0.643016, -0.773965, 0.427129, -0.744326, 0.264616,
            -0.451747, -0.770709, -0.46528, -0.753247, -0.653873, 0.3116, -0.634035, 0.285776,
            -0.583039, -0.693977, -0.569674, -0.447374, -0.56846, 0.349278, -0.655684, 0.386892,
            -0.434764, -0.756521, -0.437735, -0.782789, -0.616567, 0.328539, -0.667463, 0.319599,
            0.644884, 0.308169, 0.602023, 0.673845, -1.053043, -0.375226, -0.934995, -0.68549,
            0.660098, 0.663623, 0.660141, 0.678363, -1.022304, -0.774174, -1.027415, -0.819097,
            0.658113, 0.554834, 0.666112, 0.455174, -1.163169, -0.842035, -1.138139, -0.637933,
            0.646995, 0.665403, 0.658703, 0.660138, -0.987821, -0.774976, -1.010126, -0.755907,
        ],
        [
            -0.260293, -0.479464, -0.186321, -1.01881, -0.718401, -0.232432, -0.616169, -0.418544,
            -0.262749, -1.15677, -0.275581, -1.120685, -0.57086, -0.427412, -0.515694, -0.469361,
            -0.37913, -1.007703, -0.338954, -0.773174, -0.433049, -0.377177, -0.543975, -0.3232,
            -0.247053, -1.14836, -0.247192, -1.17264, -0.48911, -0.380033, -0.59579, -0.419563,
            0.638794, 0.43775, 0.543325, 0.86014, -0.998715, -0.382871, -0.86872, -0.647557,
            0.658783, 0.783635, 0.643126, 0.811325, -0.863774, -0.693241, -0.897773, -0.748481,
            0.591912, 0.656392, 0.616423, 0.585804, -1.062255, -0.793929, -1.084356, -0.625123,
            0.620745, 0.821062, 0.659316, 0.764815, -0.890816, -0.728861, -0.828253, -0.667202,
        ],
    ];
    for (v15, packed) in [(false, false), (true, false), (false, true)] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({
            "in_channels":2,"out_channels":2,"num_attention_heads":2,"attention_head_dim":8,"num_layers":1,
            "num_refiner_layers":1,"mlp_ratio":4.0,"patch_size":2,"patch_size_t":1,"qk_norm":"rms_norm",
            "text_embed_dim":10,"rope_theta":256.0,"rope_axes_dim":[4,2,2]
        });
        let model = if v15 {
            cfg["_class_name"] = json!("HunyuanVideo15Transformer3DModel");
            cfg["text_embed_2_dim"] = json!(8);
            cfg["image_embed_dim"] = json!(6);
            cfg["use_meanflow"] = json!(true);
            HunyuanVideo::V15 {
                byt5_tokens: 2,
                image_tokens: 2,
            }
        } else {
            cfg["_class_name"] = json!("HunyuanVideoTransformer3DModel");
            cfg["num_single_layers"] = json!(1);
            cfg["pooled_projection_dim"] = json!(8);
            cfg["guidance_embeds"] = json!(true);
            if packed {
                cfg["_class_name"] = json!("HunyuanVideoFramepackTransformer3DModel");
                cfg["image_proj_dim"] = json!(6);
                cfg["has_image_proj"] = json!(true);
                cfg["has_clean_x_embedder"] = json!(true);
                HunyuanVideo::Framepack {
                    image_tokens: 2,
                    indices: [&[8, 9], &[0], &[6, 7], &[2, 3, 5]],
                }
            } else {
                HunyuanVideo::Base
            }
        };
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(
            &dir,
            if v15 {
                Fixture::V15
            } else if packed {
                Fixture::Framepack
            } else {
                Fixture::Video
            },
        );
        let build = |extent| {
            import_hunyuan_video(
                &dir,
                model,
                VideoGeometry {
                    batch: 1,
                    text_tokens: 3,
                    extent,
                },
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(build([2, 3, 4]).is_err());
        if packed {
            assert!(build([3, 4, 4]).is_err());
        }
        let graph = build([2, 4, 4])?;
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        for case in if v15 {
            1..3
        } else if packed {
            3..4
        } else {
            0..1
        } {
            let mut req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input(
                "sample",
                Tensor::from_slice_f32(&values(64), &[1, 2, 2, 4, 4])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[3.7], &[1])?)
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
            );
            if v15 {
                let image = if case == 2 { vec![0.; 12] } else { values(12) };
                req = req
                    .with_input(
                        "encoder_hidden_states_2",
                        Tensor::from_slice_f32(&values(16), &[1, 2, 8])?,
                    )
                    .with_input("image_embeds", Tensor::from_slice_f32(&image, &[1, 2, 6])?)
                    .with_input("timestep_r", Tensor::from_slice_f32(&[1.3], &[1])?);
            } else {
                req = req
                    .with_input(
                        "pooled_projections",
                        Tensor::from_slice_f32(&values(8), &[1, 8])?,
                    )
                    .with_input("guidance", Tensor::from_slice_f32(&[2.5], &[1])?);
            }
            if packed {
                req = req.with_input(
                    "image_embeds",
                    Tensor::from_slice_f32(&values(12), &[1, 2, 6])?,
                );
                for (name, frames) in [
                    ("latents_clean", 1),
                    ("latents_history_2x", 2),
                    ("latents_history_4x", 3),
                ] {
                    req = req.with_input(
                        name,
                        Tensor::from_slice_f32(&values(frames * 32), &[1, 2, frames as i64, 4, 4])?,
                    );
                }
            }
            let result = engine.run_pipeline_outputs(req)?;
            let y = result.aggregate("noise_pred").unwrap();
            assert_eq!(y.shape(), [1, 2, 2, 4, 4]);
            for (i, (a, b)) in y.to_vec_f32()?.iter().zip(references[case]).enumerate() {
                assert!((a - b).abs() < 5e-5, "case {case} at {i}: {a} vs {b}");
            }
        }
        cfg["text_embed_dim"] = json!(11);
        write(root.path(), "transformer/config.json", cfg.clone());
        assert!(
            format!("{:#}", build([2, 4, 4]).err().unwrap())
                .contains("context_embedder.proj_in.weight")
        );
        cfg["text_embed_dim"] = json!(10);
        cfg["rope_axes_dim"] = json!([2, 2, 2]);
        write(root.path(), "transformer/config.json", cfg);
        assert!(build([2, 4, 4]).is_err());
    }
    Ok(())
}

// Diffusers 0fe91f03 CPU. Unequal patch axes catch incorrect channel and
// time interleaving. Guidance follows the reference-time average.
#[test]
fn hunyuan_image_spatial_and_volumetric_predictions() -> Result<()> {
    let expected: [&[f32]; 2] = [
        &[
            -0.342967, -0.572235, -0.172873, -0.304199, -0.136652, -1.079312, -0.23509, -0.273053,
            -0.228003, -0.991574, -0.144418, -0.322483, -0.238409, -1.005906, -0.035963, -0.492175,
            0.473548, 0.161042, -1.059352, -0.243257, 0.426672, 0.31241, -0.790362, -0.383707,
            0.453793, 0.37177, -0.904775, -0.496797, 0.408807, 0.422998, -0.895956, -0.643227,
        ],
        &[
            -0.131802, -0.721864, -0.158648, -0.70532, -0.174642, -0.714068, -0.173354, -0.944248,
            -0.472072, -0.432954, -0.417324, -0.485069, -0.368902, -0.547521, -0.440435, -0.330463,
            -0.347574, -0.929826, -0.178152, -0.905085, -0.14861, -0.709529, -0.168511, -0.706417,
            -0.170541, -0.437751, -0.314404, -0.482675, -0.441857, -0.457103, -0.390318, -0.515855,
            0.512939, 0.477903, 0.499425, 0.504949, 0.476509, 0.535767, 0.610321, 0.458884,
            -0.838984, -0.247646, -0.862495, -0.321464, -0.866068, -0.399881, -0.876734, -0.369718,
            0.483352, 0.436644, 0.456116, 0.53495, 0.507991, 0.491409, 0.488915, 0.520121,
            -1.012035, -0.545852, -0.850552, -0.419445, -0.854697, -0.287736, -0.867281, -0.362195,
        ],
    ];
    for (index, reference) in expected.into_iter().enumerate() {
        let volume = index == 1;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({
            "_class_name":"HunyuanImageTransformer2DModel",
            "in_channels":2,"out_channels":2,"num_attention_heads":2,"attention_head_dim":8,
            "num_layers":1,"num_single_layers":1,"num_refiner_layers":1,"mlp_ratio":4.0,
            "patch_size":[1,4],"qk_norm":"rms_norm","guidance_embeds":true,"text_embed_dim":10,
            "rope_theta":256.0,"rope_axes_dim":[4,4],"use_meanflow":volume
        });
        let (kind, extent, shape) = if volume {
            cfg["patch_size"] = json!([2, 1, 2]);
            cfg["rope_axes_dim"] = json!([4, 2, 2]);
            cfg["text_embed_2_dim"] = json!(8);
            (Fixture::Volume, [4, 2, 4], vec![1, 2, 4, 2, 4])
        } else {
            (Fixture::Spatial, [1, 2, 8], vec![1, 2, 2, 8])
        };
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(&dir, kind);
        let build = |extent, tokens| {
            import_hunyuan_image(
                &dir,
                VideoGeometry {
                    batch: 1,
                    text_tokens: 3,
                    extent,
                },
                tokens,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let tokens = volume.then_some(2);
        assert!(build(extent, (!volume).then_some(2)).is_err());
        assert!(build([3, 2, 8], tokens).is_err());
        let graph = build(extent, tokens)?;
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let mut req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(reference.len()), &shape)?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[3.7], &[1])?)
        .with_input("guidance", Tensor::from_slice_f32(&[2.5], &[1])?)
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
        );
        if volume {
            req = req
                .with_input(
                    "encoder_hidden_states_2",
                    Tensor::from_slice_f32(&values(16), &[1, 2, 8])?,
                )
                .with_input("timestep_r", Tensor::from_slice_f32(&[1.3], &[1])?);
        }
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), shape.as_slice());
        for (i, (actual, expected)) in y.to_vec_f32()?.iter().zip(reference).enumerate() {
            assert!(
                (actual - expected).abs() < 5e-5,
                "rank {} at {i}: {actual} vs {expected}",
                shape.len()
            );
        }
        cfg["patch_size"] = if volume {
            json!([1, 4])
        } else {
            json!([1, 1, 4])
        };
        write(root.path(), "transformer/config.json", cfg);
        assert!(build(extent, tokens).is_err());
    }
    Ok(())
}
