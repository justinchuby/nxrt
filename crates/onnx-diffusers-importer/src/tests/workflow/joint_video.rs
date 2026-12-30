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
    Motif {
        vision: bool,
        dual: bool,
        single: bool,
        decoder: usize,
    },
}
fn weights(dir: &Path, kind: Fixture) {
    use Fixture::*;
    let motif = matches!(kind, Motif { .. });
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
            if motif {
                layer("context_embedder.linear_1", &[16, 10], true);
                layer("context_embedder.linear_2", &[16, 16], true);
            } else {
                for (key, width) in [("timestep", 256), ("text", 10)] {
                    let name = format!("context_embedder.time_text_embed.{key}_embedder");
                    layer(&format!("{name}.linear_1"), &[16, width], true);
                    layer(&format!("{name}.linear_2"), &[16, 16], true);
                }
                layer("context_embedder.proj_in", &[16, 10], true);
                let n = "context_embedder.token_refiner.refiner_blocks.0";
                for norm in ["norm1", "norm2"] {
                    layer(&format!("{n}.{norm}"), &[16], true);
                }
                for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
                    layer(&format!("{n}.attn.{proj}"), &[16, 16], true);
                }
                layer(&format!("{n}.ff.net.0.proj"), &[64, 16], true);
                layer(&format!("{n}.ff.net.2"), &[16, 64], true);
                layer(&format!("{n}.norm_out.linear"), &[32, 16], true);
            }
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
            if v15 || matches!(kind, Motif { vision: true, .. }) {
                layer("image_embedder.norm_in", &[6], true);
                layer("image_embedder.linear_1", &[6, 6], true);
                layer("image_embedder.linear_2", &[16, 6], true);
                layer("image_embedder.norm_out", &[16], true);
            }
            if v15 {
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
                Video | Framepack | Motif { .. } => "time_text_embed",
            };
            let mut time = |name: &str| {
                layer(&format!("{stem}.{name}.linear_1"), &[16, 256], true);
                layer(&format!("{stem}.{name}.linear_2"), &[16, 16], true);
            };
            time("timestep_embedder");
            if !v15 && !motif {
                time("guidance_embedder");
            }
            if matches!(kind, V15 | Volume) {
                time("timestep_embedder_r");
            }
            if matches!(kind, Video | Framepack) {
                layer("time_text_embed.text_embedder.linear_1", &[16, 8], true);
                layer("time_text_embed.text_embedder.linear_2", &[16, 16], true);
            }
            let depth = if v15 {
                0
            } else if motif {
                2
            } else {
                1
            };
            for i in 0..depth {
                let n = format!("single_transformer_blocks.{i}");
                for key in ["norm_q", "norm_k"] {
                    layer(&format!("{n}.attn.{key}"), &[8], false);
                }
                for key in ["to_q", "to_k", "to_v"] {
                    layer(&format!("{n}.attn.{key}"), &[16, 16], true);
                }
                layer(&format!("{n}.norm.linear"), &[48, 16], true);
                layer(&format!("{n}.proj_mlp"), &[64, 16], true);
                layer(&format!("{n}.proj_out"), &[16, 80], true);
            }
            if let Motif {
                dual,
                single,
                decoder,
                ..
            } = kind
            {
                let mut cross = |n: &str| {
                    for key in ["norm_q", "norm_k"] {
                        layer(&format!("{n}.cross_attn.{key}"), &[8], false);
                    }
                    for key in ["to_q", "to_k", "to_v", "to_out.0"] {
                        layer(&format!("{n}.cross_attn.{key}"), &[16, 16], true);
                    }
                };
                if dual {
                    cross("transformer_blocks.0");
                }
                if single {
                    for i in 0..depth - decoder {
                        cross(&format!("single_transformer_blocks.{i}"));
                    }
                }
            }
        },
    );
}
#[test]
fn hunyuan_joint_video_image_mask_and_packed_history() -> Result<()> {
    let mut comparisons = References::default();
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
        let mut cfg = video_config();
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
        crate::tests::quality::assert_clean(&graph.graph);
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
            comparisons.compare(
                &y.to_vec_f32()?,
                &references[case],
                5e-5,
                format_args!("case {case}"),
            );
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
    comparisons.finish()
}

// Diffusers 0fe91f03 CPU. Unequal patch axes catch incorrect channel and
// time interleaving. Guidance follows the reference-time average.
#[test]
fn hunyuan_image_spatial_and_volumetric_predictions() -> Result<()> {
    let mut comparisons = References::default();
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
        crate::tests::quality::assert_clean(&graph.graph);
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
        comparisons.compare(
            &y.to_vec_f32()?,
            reference,
            5e-5,
            format_args!("rank {}", shape.len()),
        );
        cfg["patch_size"] = if volume {
            json!([1, 4])
        } else {
            json!([1, 1, 4])
        };
        write(root.path(), "transformer/config.json", cfg);
        assert!(build(extent, tokens).is_err());
    }
    comparisons.finish()
}

// Diffusers 0fe91f03 CPU. Test both cross-attention switches independently,
// including a decoder restart from the original patches.
#[test]
fn motif_video_text_attention_and_decoder() -> Result<()> {
    let mut comparisons = References::default();
    for (vision, dual, single, decoder, reference) in [
        (
            false,
            false,
            false,
            0,
            [
                -0.475113, -0.92462, -0.323856, -1.205751, -0.566489, -0.430931, -0.472892,
                -0.399564, -0.311004, -1.311147, -0.358957, -1.265492, -0.372462, -0.493126,
                -0.287007, -0.541032, -0.48351, -1.196035, -0.499907, -1.068928, -0.207811,
                -0.500379, -0.344391, -0.484977, -0.345521, -1.304629, -0.284067, -1.341405,
                -0.317697, -0.397026, -0.40856, -0.467066, 0.75415, 0.691175, 0.591038, 0.902197,
                -0.796076, -1.229901, -0.663469, -1.305323, 0.624649, 0.802137, 0.603931, 0.818308,
                -0.614826, -1.236838, -0.666904, -1.328423, 0.577464, 0.687304, 0.66718, 0.71286,
                -0.78479, -1.333686, -0.824266, -1.32503, 0.618829, 0.851244, 0.629027, 0.783141,
                -0.665716, -1.341365, -0.579291, -1.192683,
            ],
        ),
        (
            true,
            true,
            true,
            0,
            [
                -0.411313, -0.437091, -0.310864, -0.606007, -0.474908, 0.166807, -0.547177,
                0.10461, -0.301525, -0.698915, -0.322688, -0.668102, -0.497989, 0.080476,
                -0.444711, 0.030378, -0.410881, -0.658686, -0.415835, -0.538701, -0.357117,
                0.027102, -0.412011, 0.088592, -0.323083, -0.676843, -0.290347, -0.714283,
                -0.444225, 0.124239, -0.524117, 0.106371, 0.261954, -0.280921, 0.180935, -0.127954,
                -0.342346, -0.254993, -0.19329, -0.173313, 0.269671, -0.153905, 0.240336,
                -0.128281, -0.136922, -0.258382, -0.166767, -0.316025, 0.256512, -0.156919,
                0.256383, -0.213072, -0.290828, -0.432046, -0.322377, -0.35271, 0.226088,
                -0.144531, 0.28282, -0.167601, -0.177177, -0.252203, -0.122145, -0.228371,
            ],
        ),
        (
            true,
            true,
            true,
            1,
            [
                -0.208638, -0.767024, -0.092409, -0.995821, -1.227757, 0.433623, -0.809884,
                0.354712, 0.026945, -0.982812, -0.039959, -0.946625, -0.745275, 0.281759,
                -0.703011, 0.22299, -0.221181, -0.980553, -0.224206, -0.856031, -0.718557,
                0.235215, -0.963726, 0.325273, -0.061842, -1.070772, 0.065362, -1.019082,
                -0.650254, 0.355443, -0.774624, 0.30649, 0.711909, 0.8681, 0.330174, 0.778715,
                -0.217037, -1.603874, -0.000488, -1.277685, 0.142611, 0.747604, 0.165423, 0.810888,
                0.126552, -1.312164, 0.085838, -1.446995, 0.353469, 0.865449, 0.5065, 0.905845,
                -0.144229, -1.797481, -0.173748, -1.760951, 0.243978, 0.779181, 0.153075, 0.723197,
                0.05655, -1.36865, 0.152333, -1.244647,
            ],
        ),
        (
            true,
            true,
            false,
            0,
            [
                -0.334524, -0.434013, -0.224199, -0.599641, -0.493728, 0.075801, -0.563779,
                0.003244, -0.21267, -0.692362, -0.235315, -0.661599, -0.518984, -0.023353,
                -0.46538, -0.071183, -0.328537, -0.65342, -0.336155, -0.534379, -0.378757,
                -0.069377, -0.431988, -0.005164, -0.235678, -0.669777, -0.200962, -0.707858,
                -0.463576, 0.021953, -0.545351, 0.001721, 0.215997, -0.232725, 0.125743, -0.076191,
                -0.25811, -0.184455, -0.100243, -0.09503, 0.213545, -0.099532, 0.185825, -0.075192,
                -0.041424, -0.175751, -0.07267, -0.234844, 0.207424, -0.105712, 0.208615,
                -0.163581, -0.200542, -0.355286, -0.235122, -0.278911, 0.170389, -0.091489,
                0.226135, -0.112644, -0.083527, -0.172372, -0.026115, -0.145255,
            ],
        ),
        (
            true,
            false,
            true,
            0,
            [
                -0.594045, -0.921121, -0.420473, -1.189328, -0.564189, -0.233892, -0.479601,
                -0.261411, -0.404235, -1.292471, -0.451977, -1.250555, -0.373806, -0.351783,
                -0.286534, -0.398429, -0.568459, -1.183085, -0.598622, -1.06007, -0.204898,
                -0.358925, -0.345019, -0.315454, -0.441563, -1.291001, -0.377624, -1.320497,
                -0.322397, -0.257107, -0.41004, -0.326368, 0.826557, 0.55624, 0.654505, 0.801127,
                -0.952372, -1.273137, -0.804489, -1.334584, 0.680404, 0.690341, 0.657979, 0.70563,
                -0.7431, -1.254042, -0.794519, -1.349278, 0.621608, 0.574469, 0.722277, 0.591678,
                -0.897035, -1.352732, -0.956935, -1.351032, 0.680116, 0.745519, 0.685139, 0.67143,
                -0.802406, -1.365454, -0.708009, -1.208658,
            ],
        ),
        (
            true,
            false,
            false,
            2,
            [
                -0.382044, -1.451014, -0.329614, -1.676268, -0.111311, -0.492479, 0.002126,
                -0.288045, -0.384571, -1.558181, -0.374955, -1.560209, 0.121122, -0.211379,
                0.161755, -0.315658, -0.383931, -1.430094, -0.387506, -1.427851, 0.180947,
                -0.522589, 0.112757, -0.557465, -0.385045, -1.676036, -0.38517, -1.562794,
                0.166169, -0.22448, 0.087303, -0.162007, 0.384547, 0.283016, 0.264074, 0.26636,
                -0.460633, -1.134189, -0.332129, -1.108878, 0.328812, 0.01706, 0.304843, 0.072041,
                -0.358599, -1.119239, -0.353841, -1.168566, 0.23972, 0.106183, 0.273137, 0.1626,
                -0.416316, -1.136825, -0.449213, -1.133757, 0.314858, 0.124858, 0.35017, 0.006465,
                -0.372277, -1.172448, -0.353954, -1.100454,
            ],
        ),
    ] {
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut cfg = json!({
            "_class_name":"MotifVideoTransformer3DModel","in_channels":2,"out_channels":2,
            "num_attention_heads":2,"attention_head_dim":8,"num_layers":1,"num_single_layers":2,
            "num_decoder_layers":decoder,"mlp_ratio":4.0,"patch_size":2,"patch_size_t":1,
            "qk_norm":"rms_norm","norm_type":"layer_norm","text_embed_dim":10,
            "image_embed_dim":vision.then_some(6),"rope_theta":256.0,"rope_axes_dim":[4,2,2],
            "enable_text_cross_attention_dual":dual,"enable_text_cross_attention_single":single
        });
        write(root.path(), "transformer/config.json", cfg.clone());
        weights(
            &dir,
            Fixture::Motif {
                vision,
                dual,
                single,
                decoder,
            },
        );
        let build = |tokens| {
            import_motif_video(
                &dir,
                VideoGeometry {
                    batch: 1,
                    text_tokens: 3,
                    extent: [2, 4, 4],
                },
                tokens,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(build((!vision).then_some(2)).is_err());
        let graph = build(vision.then_some(2))?;
        crate::tests::quality::assert_clean(&graph.graph);
        let cross = usize::from(dual) + usize::from(single) * (2 - decoder);
        let attentions = graph
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Attention")
            .collect::<Vec<_>>();
        assert_eq!(attentions.len(), 3 + cross);
        // Vision tokens never enter the extra text K/V stream.
        assert_eq!(
            attentions
                .iter()
                .filter(|node| {
                    let id = node.inputs()[1].unwrap();
                    graph.graph.value(id).shape()[2].as_static() == Some(3)
                })
                .count(),
            cross
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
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
        if vision {
            req = req.with_input(
                "image_embeds",
                Tensor::from_slice_f32(&values(12), &[1, 2, 6])?,
            );
        }
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), [1, 2, 2, 4, 4]);
        comparisons.compare(
            &y.to_vec_f32()?,
            &reference,
            5e-5,
            format_args!("{dual} {single} {decoder}"),
        );
        cfg["num_decoder_layers"] = json!(3);
        write(root.path(), "transformer/config.json", cfg);
        assert!(build(vision.then_some(2)).is_err());
    }
    comparisons.finish()
}

fn video_config() -> serde_json::Value {
    json!({
        "in_channels":2,"out_channels":2,"num_attention_heads":2,"attention_head_dim":8,"num_layers":1,
        "num_refiner_layers":1,"mlp_ratio":4.0,"patch_size":2,"patch_size_t":1,"qk_norm":"rms_norm",
        "text_embed_dim":10,"rope_theta":256.0,"rope_axes_dim":[4,2,2]
    })
}
#[test]
fn hunyuan_distilled_flow_runs_once_per_step() -> Result<()> {
    let tmp = tempdir()?;
    let root = tmp.path();
    super::volume::grouped_fixture(&root.join("vae"));
    let mut cfg = video_config();
    cfg["_class_name"] = json!("HunyuanVideoTransformer3DModel");
    cfg["num_single_layers"] = json!(1);
    cfg["pooled_projection_dim"] = json!(8);
    cfg["guidance_embeds"] = json!(true);
    write(root, "transformer/config.json", cfg);
    weights(&root.join("transformer"), Fixture::Video);
    write(
        root,
        "model_index.json",
        json!({"_class_name":"HunyuanVideoPipeline","vae":["diffusers","AutoencoderKLHunyuanVideo"],"transformer":["diffusers","HunyuanVideoTransformer3DModel"],"scheduler":["diffusers","FlowMatchEulerDiscreteScheduler"],"text_encoder":["transformers","LlamaModel"],"tokenizer":["transformers","LlamaTokenizerFast"],"text_encoder_2":["transformers","CLIPTextModel"],"tokenizer_2":["transformers","CLIPTokenizer"]}),
    );
    write(
        root,
        "scheduler/scheduler_config.json",
        json!({"_class_name":"FlowMatchEulerDiscreteScheduler","num_train_timesteps":1000,"shift":7.,"use_dynamic_shifting":false}),
    );
    let import = |budget| {
        let mut o = media_options(NoiseInput::Supplied, 1, 2);
        o.t5_tokens = std::num::NonZeroUsize::new(3);
        o.latent_height = Some(4);
        o.latent_width = Some(4);
        o.max_output_pixels = budget;
        import_conditioned_video(root, 2, Arc::new(Admission), o)
    };
    assert!(import(1279).is_err());
    let mut engine = package(root, import(1280)?)?;
    // Diffusers 0.44.0, explicit unit sigmas, shift 7. Model time and
    // distilled guidance both use training units. Green channel at (3,4).
    for (steps, scale, expected) in [
        (
            2,
            None,
            [0.38408157, 0.38413802, 0.3842318, 0.38428026, 0.38411498],
        ),
        (
            3,
            Some(2.5),
            [0.42191586, 0.42208076, 0.4219144, 0.42194217, 0.42261136],
        ),
        (
            1,
            Some(0.),
            [0.38817444, 0.38828138, 0.38851768, 0.3887446, 0.38890195],
        ),
    ] {
        let mut req =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input(
                    "noise",
                    Tensor::from_slice_f32(&values(64), &[1, 2, 2, 4, 4])?,
                )
                .with_input(
                    "encoder_hidden_states",
                    Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
                )
                .with_input(
                    "pooled_projections",
                    Tensor::from_slice_f32(&values(8), &[1, 8])?,
                );
        if let Some(v) = scale {
            req = req
                .with_input("steps", Tensor::from_slice_i64(&[steps], &[])?)
                .with_input("guidance_scale", Tensor::from_slice_f32(&[v], &[])?);
        }
        let out = engine.run_pipeline_outputs(req)?;
        let y = out.aggregate("video").unwrap();
        assert_eq!(y.shape(), &[5, 3, 16, 16]);
        let data = y.to_vec_f32()?;
        for (frame, v) in expected.into_iter().enumerate() {
            let actual = data[(3 * frame + 1) * 256 + 52];
            assert!(
                (actual - v).abs() < 3e-5,
                "{steps} steps, frame {frame}: {actual} vs {v}"
            );
        }
        let calls = engine.component_invocations();
        assert_eq!(calls["transformer"], steps as u64);
        for name in ["sampling_grid", "distill", "vae"] {
            assert_eq!(calls[name], 1);
        }
    }
    Ok(())
}
