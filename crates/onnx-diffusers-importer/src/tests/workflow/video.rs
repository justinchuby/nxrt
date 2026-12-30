use super::*;
mod animate;

fn snapshot(model: VideoDenoiser, depth: usize) -> TempDir {
    fixture(model, depth, false)
}

fn fixture(model: VideoDenoiser, depth: usize, image: bool) -> TempDir {
    checkpoint(model, depth, image, None)
}
fn checkpoint(model: VideoDenoiser, depth: usize, image: bool, gain: Option<usize>) -> TempDir {
    with_output(model, depth, image, gain, 1, 10)
}
pub(super) fn with_output(
    model: VideoDenoiser,
    depth: usize,
    image: bool,
    gain: Option<usize>,
    channels: usize,
    text: usize,
) -> TempDir {
    let animate = matches!(model, VideoDenoiser::WanAnimate { .. });
    let helios = matches!(model, VideoDenoiser::Helios { .. });
    let far = matches!(model, VideoDenoiser::AnyFlowFar { .. });
    let dual = far || matches!(model, VideoDenoiser::AnyFlow { .. });
    let paired = image && matches!(model, VideoDenoiser::Wan { .. });
    let edit = matches!(model, VideoDenoiser::ChronoEdit { .. });
    let sky = matches!(model, VideoDenoiser::SkyReelsV2 { .. });
    let vace = matches!(model, VideoDenoiser::WanVace { .. });
    let root = tempdir().unwrap();
    let t = if helios || dual || sky || image { 1 } else { 2 };
    let name = if animate {
        "WanAnimateTransformer3DModel"
    } else if helios {
        "HeliosTransformer3DModel"
    } else if far {
        "AnyFlowFARTransformer3DModel"
    } else if dual {
        "AnyFlowTransformer3DModel"
    } else if edit {
        "ChronoEditTransformer3DModel"
    } else if sky {
        "SkyReelsV2Transformer3DModel"
    } else if vace {
        "WanVACETransformer3DModel"
    } else {
        "WanTransformer3DModel"
    };
    let mut cfg = json!({"_class_name":name,"patch_size":[t,2,2],"num_attention_heads":2,"attention_head_dim":8,
 "in_channels":2,"out_channels":channels,"text_dim":text,"freq_dim":8,"ffn_dim":24,"num_layers":depth,
 "cross_attn_norm":!sky,"qk_norm":"rms_norm_across_heads","eps":1e-6,"image_dim":null,
 "added_kv_proj_dim":null,"rope_max_seq_len":16,"pos_embed_seq_len":null});
    if animate {
        cfg["in_channels"] = json!(8);
        cfg["latent_channels"] = json!(2);
        cfg["motion_encoder_channel_sizes"] = json!({"4":5,"8":4});
        cfg["motion_encoder_size"] = json!(8);
        cfg["motion_style_dim"] = json!(6);
        cfg["motion_dim"] = json!(3);
        cfg["motion_encoder_dim"] = json!(8);
        cfg["face_encoder_hidden_dim"] = json!(6);
        cfg["face_encoder_num_heads"] = json!(2);
        cfg["inject_face_latents_blocks"] = json!(1);
        cfg["motion_encoder_batch_size"] = json!(3);
    }
    if helios {
        cfg.as_object_mut().unwrap().remove("rope_max_seq_len");
        cfg["rope_dim"] = json!([4, 2, 2]);
        cfg["rope_theta"] = json!(10000.0);
        cfg["has_multi_term_memory_patch"] = json!(true);
        cfg["guidance_cross_attn"] = json!(gain != Some(2));
        cfg["zero_history_timestep"] = json!(gain != Some(2));
        cfg["is_amplify_history"] = json!(gain.is_some());
        cfg["history_scale_mode"] = json!(if gain == Some(1) {
            "scalar"
        } else {
            "per_head"
        });
    }
    if sky {
        cfg["num_frame_per_block"] = json!(2);
        cfg["inject_sample_info"] = json!(false);
    }
    if vace {
        cfg["vace_in_channels"] = json!(3);
        cfg["vace_layers"] = json!([0, 2]);
    }
    if image {
        cfg["image_dim"] = json!(12);
        cfg["added_kv_proj_dim"] = json!(16);
        if paired {
            cfg["pos_embed_seq_len"] = json!(6);
        }
    }
    if dual {
        let obj = cfg.as_object_mut().unwrap();
        for k in ["qk_norm", "added_kv_proj_dim", "pos_embed_seq_len"] {
            obj.remove(k);
        }
        cfg["gate_value"] = json!(0.375);
        cfg["deltatime_type"] = json!(if image || far { "t-r" } else { "r" });
        cfg["cross_attn_norm"] = json!(!image);
        if far {
            cfg["compressed_patch_size"] = json!([1, 4, 4]);
            cfg["full_chunk_limit"] = json!(2);
            cfg["chunk_partition"] = json!([1, 2, 1]);
        }
    }
    write(root.path(), "transformer/config.json", cfg);
    let names = || {
        (0..depth)
            .map(|i| format!("blocks.{i}"))
            .chain((0..if vace { 2 } else { 0 }).map(|i| format!("vace_blocks.{i}")))
    };
    named_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        if animate { "F16" } else { "F32" },
        |name, n| {
            if animate {
                let mut w = distinct_weights(name, n);
                if name.starts_with("motion_encoder.") && name.ends_with("weight") {
                    for x in &mut w {
                        *x *= 7.;
                    }
                }
                w
            } else if helios {
                distinct_weights(name, n)
            } else {
                weight_values(name.strip_prefix("vace_").unwrap_or(name), n)
            }
        },
        |tensor| {
            if animate {
                animate::weights(tensor);
            }
            if paired {
                tensor("condition_embedder.image_embedder.pos_embed", &[1, 6, 12]);
            }
            tensor(
                if helios {
                    "norm_out.scale_shift_table"
                } else {
                    "scale_shift_table"
                },
                &[1, 2, 16],
            );
            for n in names() {
                if let Some(width) = gain {
                    tensor(&format!("{n}.attn1.history_key_scale"), &[width]);
                }
                if image && !dual {
                    tensor(&format!("{n}.attn2.norm_added_k.weight"), &[16]);
                }
                tensor(&format!("{n}.scale_shift_table"), &[1, 6, 16]);
                for a in ["attn1", "attn2"] {
                    for axis in ["q", "k"] {
                        tensor(&format!("{n}.{a}.norm_{axis}.weight"), &[16]);
                    }
                }
            }
            let mut pair = |n: &str, s: &[usize]| {
                tensor(&format!("{n}.weight"), s);
                tensor(&format!("{n}.bias"), &s[..1]);
            };
            if image {
                let n = "condition_embedder.image_embedder";
                pair(&format!("{n}.norm1"), &[12]);
                pair(&format!("{n}.ff.net.0.proj"), &[12, 12]);
                pair(&format!("{n}.ff.net.2"), &[16, 12]);
                pair(&format!("{n}.norm2"), &[16]);
                if !dual {
                    for n in names() {
                        pair(&format!("{n}.attn2.add_k_proj"), &[16, 16]);
                        pair(&format!("{n}.attn2.add_v_proj"), &[16, 16]);
                    }
                }
            }
            if dual {
                pair("condition_embedder.delta_embedder.linear_1", &[16, 8]);
                pair("condition_embedder.delta_embedder.linear_2", &[16, 16]);
            }
            if far {
                pair("far_patch_embedding", &[16, 2, 1, 4, 4]);
            }
            if helios {
                pair("patch_short", &[16, 2, 1, 2, 2]);
                pair("patch_mid", &[16, 2, 2, 4, 4]);
                pair("patch_long", &[16, 2, 4, 8, 8]);
            }
            pair(
                "patch_embedding",
                &[16, if animate { 8 } else { 2 }, t, 2, 2],
            );
            if vace {
                pair("vace_patch_embedding", &[16, 3, t, 2, 2]);
                pair("vace_blocks.0.proj_in", &[16, 16]);
                for i in 0..2 {
                    pair(&format!("vace_blocks.{i}.proj_out"), &[16, 16]);
                }
            }
            pair("proj_out", &[4 * t * channels, 16]);
            pair("condition_embedder.time_proj", &[96, 16]);
            for (k, width) in [("time", 8), ("text", text)] {
                pair(
                    &format!("condition_embedder.{k}_embedder.linear_1"),
                    &[16, width],
                );
                pair(
                    &format!("condition_embedder.{k}_embedder.linear_2"),
                    &[16, 16],
                );
            }
            for n in names() {
                if !(sky || dual && image) {
                    pair(&format!("{n}.norm2"), &[16]);
                }
                for a in ["attn1", "attn2"] {
                    for k in ["to_q", "to_k", "to_v", "to_out.0"] {
                        pair(&format!("{n}.{a}.{k}"), &[16, 16]);
                    }
                }
                pair(&format!("{n}.ffn.net.0.proj"), &[24, 16]);
                pair(&format!("{n}.ffn.net.2"), &[16, 24]);
            }
        },
    );
    root
}

// Diffusers 0fe91f0 CPU. Wan uses two-frame patches and full attention.
// SkyReels uses single-frame patches and causal groups of two frames.
#[test]
fn native_video_patch_order_and_frame_visibility() -> Result<()> {
    let mut comparisons = References::default();
    for (sky, expected) in [
        (
            false,
            [
                1.066066, -0.558387, 1.041487, -0.553579, -1.446209, -1.053136, -1.446439,
                -0.960579, 1.111154, -0.476353, 1.173405, -0.644729, -1.498613, -1.025066,
                -1.414694, -1.13287, -0.918402, 1.242897, -0.980428, 1.316056, 1.255235, 0.739442,
                1.230675, 0.830995, -1.072733, 1.322065, -0.792676, 1.389585, 1.294888, 0.912956,
                1.352098, 0.771533, 1.355628, -0.517365, 1.338432, -0.788062, -1.543606, -1.246957,
                -1.6975, -1.2908, 1.041172, -0.552942, 1.001057, -0.536527, -1.446518, -0.96165,
                -1.403205, -0.973771, -0.712387, 1.341393, -0.669945, 1.397212, 1.53536, 0.795609,
                1.511275, 0.785131, -0.980166, 1.316, -1.053975, 1.37758, 1.230384, 0.831044,
                1.191405, 0.908677,
            ],
        ),
        (
            true,
            [
                1.077761, -0.511066, 1.10923, -0.542245, -1.380273, -0.981147, -1.42159, -0.99278,
                1.194898, -0.72445, 1.231121, -0.757216, -1.484025, -1.131513, -1.525495,
                -1.147869, 1.186576, -0.483559, 1.14687, -0.527351, -1.471871, -1.048614,
                -1.477556, -0.977857, 1.154351, -0.587222, 1.199655, -0.668615, -1.479966,
                -1.009163, -1.518333, -1.137499, 1.202415, -0.625943, 1.163119, -0.46015,
                -1.589919, -1.1957, -1.445973, -1.050916, 1.105392, -0.537187, 1.1358, -0.567557,
                -1.42073, -1.00223, -1.460155, -1.013398, 1.225513, -0.751724, 1.18148, -0.607173,
                -1.524328, -1.160633, -1.564713, -1.185142, 1.142691, -0.52184, 1.08955, -0.521296,
                -1.477162, -0.988165, -1.400219, -0.996835,
            ],
        ),
    ] {
        let model = |extent| {
            if sky {
                VideoDenoiser::SkyReelsV2 { extent }
            } else {
                VideoDenoiser::Wan { extent }
            }
        };
        let root = snapshot(model([4; 3]), 2);
        let dir = root.path().join("transformer");
        let build = |extent| {
            model(extent).import(
                &dir,
                1,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let component = build([4, 4, 4])?;
        let slices = component
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Slice")
            .flat_map(|n| n.outputs().iter().flatten().copied())
            .collect::<std::collections::HashSet<_>>();
        let mut sliced_inputs = [0; 3];
        let mut count = 0;
        for node in component
            .graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Attention")
        {
            assert_eq!(node.inputs().len(), 3);
            for (total, id) in sliced_inputs.iter_mut().zip(node.inputs()) {
                if id.is_some_and(|id| slices.contains(&id)) {
                    *total += 1;
                }
            }
            count += 1;
        }
        assert_eq!(count, if sky { 6 } else { 4 });
        // Each SkyReels block has two Q slices and only the first K/V prefix needs slicing.
        assert_eq!(sliced_inputs, if sky { [4, 2, 2] } else { [0; 3] });
        let mut engine = package(root.path(), component.into_transformer()?)?;
        let mut predict = |x: &[f32]| -> Result<Vec<f32>> {
            let req = request(x)?;
            Ok(engine
                .run_pipeline_outputs(req)?
                .aggregate("noise_pred")
                .unwrap()
                .to_vec_f32()?)
        };
        let mut x = values(128);
        let y = predict(&x)?;
        assert_eq!(y.len(), expected.len());
        comparisons.compare(&y, &expected, 2e-5, format_args!("sky {sky}"));
        for c in x.chunks_exact_mut(64) {
            for v in &mut c[32..] {
                *v += 1.;
            }
        }
        let changed = predict(&x)?;
        let delta = y[..32]
            .iter()
            .zip(&changed)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        if sky {
            assert_eq!(delta, 0.);
        } else {
            comparisons.compare(
                &[delta],
                &[0.1229],
                1e-4,
                format_args!("frame visibility delta"),
            );
        }
        assert_ne!(&y[32..], &changed[32..]);
        assert!(build([3, 4, 4]).is_err());
        assert!(build([4, 4, 3]).is_err());
        let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
        for (key, bad) in [
            ("text_dim", json!(12)),
            ("num_frame_per_block", json!(3)),
            ("rope_max_seq_len", json!(1)),
            ("image_dim", json!(10)),
        ] {
            let mut changed = cfg.clone();
            changed[key] = bad;
            write(&dir, "config.json", changed);
            assert!(build([4, 4, 4]).is_err(), "{key}");
        }
    }
    comparisons.finish()
}

fn request(x: &[f32]) -> Result<PipelineGenerateRequest> {
    Ok(PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![]),
        options: Default::default(),
    })
    .with_input("sample", Tensor::from_slice_f32(x, &[1, 2, 4, 4, 4])?)
    .with_input(
        "encoder_hidden_states",
        Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
    )
    .with_input("timestep", Tensor::from_slice_f32(&[3.25], &[1])?))
}

// CPU reference from Diffusers 0fe91f0. Injection targets are backbone layers
// zero and two, while control weights and scales are indexed zero and one.
#[test]
fn native_sparse_video_control_matches_reference_and_zero_scale_wan() -> Result<()> {
    let mut comparisons = References::default();
    let extent = [4; 3];
    let import = |root: &TempDir, model: VideoDenoiser| {
        model.import(
            &root.path().join("transformer"),
            1,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    let plain = VideoDenoiser::Wan { extent };
    let baseline = snapshot(plain, 3);
    let mut wan = package(
        baseline.path(),
        import(&baseline, plain)?.into_transformer()?,
    )?;
    let x = values(128);
    let unconditioned = wan
        .run_pipeline_outputs(request(&x)?)?
        .aggregate("noise_pred")
        .unwrap()
        .to_vec_f32()?;
    for (frames, reference) in [
        (
            2,
            [
                [
                    1.051508, -0.527811, 1.025557, -0.534694, -1.422552, -1.154963, -1.404423,
                    -1.083771, 1.05514, -0.499173, 1.070713, -0.595462, -1.432399, -1.119883,
                    -1.377529, -1.165354, -1.171036, 1.268831, -1.201789, 1.281294, 1.244857,
                    0.916629, 1.217493, 0.937259, -1.253927, 1.297966, -1.120407, 1.315045,
                    1.247975, 0.960073, 1.262898, 0.857016, 1.105001, -0.547381, 1.11266,
                    -0.699179, -1.44249, -1.155234, -1.53145, -1.221047, 1.010863, -0.552343,
                    0.986875, -0.53872, -1.397566, -1.071306, -1.374707, -1.059524, -1.137194,
                    1.385335, -1.019313, 1.424965, 1.298746, 0.912173, 1.302641, 0.852501, -1.1906,
                    1.298504, -1.216475, 1.300058, 1.204949, 0.904446, 1.180488, 0.929728,
                ],
                [
                    1.142988, -0.509884, 1.142977, -0.468135, -1.313749, -0.844139, -1.316735,
                    -0.829537, 1.201438, -0.434527, 1.242894, -0.526513, -1.376313, -0.864317,
                    -1.339742, -0.947727, -0.61596, 1.047351, -0.670176, 1.096156, 1.310448,
                    0.433363, 1.312732, 0.537699, -0.714978, 1.111217, -0.509327, 1.181364,
                    1.363174, 0.628262, 1.397567, 0.570029, 1.413882, -0.454759, 1.414947,
                    -0.565087, -1.422374, -1.107446, -1.501331, -1.063579, 1.210612, -0.456856,
                    1.195462, -0.458084, -1.37955, -0.879291, -1.3674, -0.912193, -0.364359,
                    1.043218, -0.498573, 1.066981, 1.568706, 0.519622, 1.565888, 0.583925,
                    -0.732083, 1.141521, -0.806898, 1.243129, 1.38054, 0.640211, 1.368693,
                    0.723786,
                ],
            ],
        ),
        (
            4,
            [
                [
                    1.042238, -0.530559, 1.027664, -0.547459, -1.422037, -1.152015, -1.40334,
                    -1.104008, 1.045905, -0.494818, 1.070984, -0.582981, -1.426559, -1.093848,
                    -1.389217, -1.149235, -1.163295, 1.260061, -1.183288, 1.285842, 1.236408,
                    0.897831, 1.220948, 0.918243, -1.26078, 1.305114, -1.139837, 1.337244,
                    1.236297, 0.979198, 1.261099, 0.89569, 1.120744, -0.541379, 1.129229,
                    -0.683737, -1.457922, -1.17619, -1.543133, -1.241393, 1.027441, -0.547241,
                    1.011321, -0.558176, -1.403334, -1.104318, -1.372314, -1.093955, -1.144142,
                    1.359691, -1.013059, 1.367558, 1.314075, 0.924319, 1.319007, 0.863791,
                    -1.183082, 1.285735, -1.184379, 1.298659, 1.220726, 0.918101, 1.203991,
                    0.919719,
                ],
                [
                    1.159222, -0.504413, 1.148723, -0.453455, -1.313198, -0.847744, -1.333689,
                    -0.807914, 1.207841, -0.43586, 1.25527, -0.550415, -1.371979, -0.899841,
                    -1.333342, -0.982863, -0.623473, 1.059462, -0.717158, 1.109759, 1.325028,
                    0.459851, 1.317466, 0.585286, -0.685914, 1.077747, -0.487734, 1.163837,
                    1.372445, 0.579116, 1.414014, 0.519743, 1.358426, -0.453333, 1.326508,
                    -0.559743, -1.367656, -1.056027, -1.414717, -0.989795, 1.148721, -0.453086,
                    1.128378, -0.416929, -1.334105, -0.808827, -1.345528, -0.842069, -0.335251,
                    1.037818, -0.480116, 1.076998, 1.511934, 0.474403, 1.47446, 0.517189,
                    -0.716773, 1.110033, -0.83816, 1.204555, 1.317489, 0.585402, 1.30131, 0.714171,
                ],
            ],
        ),
    ] {
        let selected = |control_frames| VideoDenoiser::WanVace {
            extent,
            control_frames,
        };
        let model = selected(frames);
        let root = snapshot(model, 3);
        let mut engine = package(root.path(), import(&root, model)?.into_transformer()?)?;
        let mut predict = |scales: &[f32]| -> Result<Vec<f32>> {
            let req = request(&x)?
                .with_input(
                    "control_hidden_states",
                    Tensor::from_slice_f32(&values(48 * frames), &[1, 3, frames as i64, 4, 4])?,
                )
                .with_input(
                    "control_hidden_states_scale",
                    Tensor::from_slice_f32(scales, &[scales.len() as i64])?,
                );
            Ok(engine
                .run_pipeline_outputs(req)?
                .aggregate("noise_pred")
                .unwrap()
                .to_vec_f32()?)
        };
        for (scales, expected) in [[0.6, -0.3], [-0.3, 0.6]].iter().zip(reference) {
            let actual = predict(scales)?;
            assert_eq!(actual.len(), expected.len());
            comparisons.compare(
                &actual,
                &expected,
                2e-5,
                format_args!("frames {frames}, scales {scales:?},"),
            );
        }
        assert_eq!(predict(&[0., 0.])?, unconditioned);
        for n in [0, 3, 6] {
            assert!(import(&root, selected(n)).is_err());
        }
        let dir = root.path().join("transformer");
        let config: Value = read_json(&dir.join("config.json"), Limits::default())?;
        for (field, bad) in [
            ("vace_layers", json!([])),
            ("vace_layers", json!([1, 2])),
            ("vace_layers", json!([0, 0])),
            ("vace_layers", json!([0, 3])),
            ("vace_in_channels", json!(4)),
        ] {
            let mut changed = config.clone();
            changed[field] = bad;
            write(&dir, "config.json", changed);
            assert!(import(&root, model).is_err(), "{field}");
        }
    }
    comparisons.finish()
}

// Diffusers 0fe91f0 CPU, paired Wan positions, grouped SkyReels and
// ChronoEdit with two temporal spans plus a consecutive three-frame clip.
#[test]
fn native_image_attention_and_edit_positions() -> Result<()> {
    let mut comparisons = References::default();
    for (model, span, reference, delta) in [
        (
            VideoDenoiser::ChronoEdit { extent: [2, 2, 4] },
            8,
            &[
                0.795744, -0.514606, 0.792355, -0.479076, -1.267246, -0.86636, -1.289398, -0.87924,
                0.828913, -0.489721, 0.84944, -0.513377, -1.374379, -0.904812, -1.405201,
                -0.911302,
            ][..],
            0.0076805,
        ),
        (
            VideoDenoiser::ChronoEdit { extent: [2, 2, 4] },
            2,
            &[
                0.795739, -0.514668, 0.79235, -0.479135, -1.267228, -0.866254, -1.289382,
                -0.879141, 0.828917, -0.489653, 0.849443, -0.513308, -1.374396, -0.904922,
                -1.405218, -0.911414,
            ][..],
            0.0076804,
        ),
        (
            VideoDenoiser::ChronoEdit { extent: [3, 2, 4] },
            8,
            &[
                0.781811, -0.425337, 0.801061, -0.448325, -1.291855, -0.874827, -1.322439,
                -0.880321, 0.858048, -0.515274, 0.836769, -0.58468, -1.409636, -0.897144, -1.38427,
                -0.953538, 0.835146, -0.396108, 0.814168, -0.431209, -1.350691, -0.912237,
                -1.355535, -0.864925,
            ][..],
            0.0081498,
        ),
        (
            VideoDenoiser::Wan { extent: [2, 2, 4] },
            0,
            &[
                0.795039, -0.513879, 0.791599, -0.478306, -1.268772, -0.86458, -1.290881,
                -0.877404, 0.828131, -0.488781, 0.84867, -0.512437, -1.375922, -0.903098,
                -1.406791, -0.909585,
            ][..],
            0.0026112,
        ),
        (
            VideoDenoiser::SkyReelsV2 { extent: [4, 2, 4] },
            0,
            &[
                0.818152, -0.467944, 0.797719, -0.524707, -1.317313, -0.845284, -1.285703,
                -0.891893, 0.809264, -0.473461, 0.830426, -0.498214, -1.363414, -0.925508,
                -1.396215, -0.932752, 0.879379, -0.440607, 0.855448, -0.472153, -1.384646,
                -0.877801, -1.385405, -0.832387, 0.80591, -0.495158, 0.80101, -0.456722, -1.329529,
                -0.90549, -1.35109, -0.917652,
            ][..],
            0.0079834,
        ),
    ] {
        let root = fixture(model, 2, true);
        let dir = root.path().join("transformer");
        let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
        if span != 0 {
            let mut changed = cfg.clone();
            changed["rope_temporal_skip_len"] = json!(span);
            write(&dir, "config.json", changed);
        }
        let build = || {
            model.import(
                &dir,
                1,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let mut engine = package(root.path(), build()?.into_transformer()?)?;
        let frames = reference.len() / 8;
        let batch = if matches!(model, VideoDenoiser::Wan { .. }) {
            2
        } else {
            1
        };
        let mut predict = |sign: f32| -> Result<Vec<f32>> {
            let image = values(batch * 36)
                .into_iter()
                .map(|v| v * sign)
                .collect::<Vec<_>>();
            let req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input(
                "sample",
                Tensor::from_slice_f32(&values(16 * frames), &[1, 2, frames as i64, 2, 4])?,
            )
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(5120), &[1, 512, 10])?,
            )
            .with_input(
                "encoder_hidden_states_image",
                Tensor::from_slice_f32(&image, &[batch as i64, 3, 12])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[3.25], &[1])?);
            Ok(engine
                .run_pipeline_outputs(req)?
                .aggregate("noise_pred")
                .unwrap()
                .to_vec_f32()?)
        };
        let y = predict(1.)?;
        assert_eq!(y.len(), reference.len());
        comparisons.compare(
            &y,
            reference,
            2e-5,
            format_args!("span {span}, frames {frames}"),
        );
        let diff = y
            .iter()
            .zip(predict(-1.)?)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        comparisons.compare(
            &[diff],
            &[delta],
            2e-5,
            format_args!("span {span}, frames {frames}, image delta"),
        );
        for (k, v) in [
            ("added_kv_proj_dim", json!(12)),
            ("pos_embed_seq_len", json!(5)),
            ("image_dim", json!(11)),
            ("rope_temporal_skip_len", json!(0)),
        ] {
            let mut changed = cfg.clone();
            changed[k] = v;
            write(&dir, "config.json", changed);
            assert!(build().is_err(), "{k}");
        }
    }
    comparisons.finish()
}

#[test]
fn anyflow_dual_timesteps_and_compressed_chunk_visibility() -> Result<()> {
    let mut comparisons = References::default();
    // Diffusers 0fe91f03 CPU. The final case prefills [1,2] then predicts [1] using its KV cache.
    let references: [&[f32]; 4] = [
        &[
            1.0683589, -0.6115469, 1.0686139, -0.5634714, -1.3121617, -0.9952526, -1.3496418,
            -1.017332, 1.1346846, -0.5798868, 1.1678638, -0.6124029, -1.4769034, -1.0657611,
            -1.5198183, -1.0788491, 1.178369, -0.6661871, 1.1528308, -0.5154279, -1.5494946,
            -1.055898, -1.4268732, -0.9470571, 1.0399182, -0.571389, 1.0375586, -0.5154252,
            -1.3139333, -0.9874889, -1.3491442, -1.010944,
        ],
        &[
            1.0379424, -0.5939728, 1.0370326, -0.5477409, -1.3067863, -0.9662259, -1.3432031,
            -0.9857317, 1.102938, -0.5656023, 1.1368442, -0.5979443, -1.4686623, -1.0330122,
            -1.5113435, -1.0471113, 1.1346519, -0.6565576, 1.1097739, -0.5048109, -1.5321321,
            -0.9983952, -1.4057573, -0.8915329, 0.9960172, -0.559532, 0.9926201, -0.5038424,
            -1.2934787, -0.9309515, -1.3290238, -0.953776,
        ],
        &[
            1.0905039, -0.550759, 1.1237799, -0.5852913, 1.1001117, -0.4341539, 1.1311679,
            -0.4662859, -1.4895885, -1.084295, -1.536_735, -1.0966319, -1.4028529, -0.9780616,
            -1.4485576, -0.9872003, 1.1055017, -0.6800665, 1.0734591, -0.5329791, 1.107353,
            -0.5681437, 1.0814011, -0.4373959, -1.424708, -1.033461, -1.4647882, -1.0775493,
            -1.5137607, -1.0906608, -1.4368749, -1.0152663, 1.1864276, -0.4783323, 1.2303715,
            -0.5534924, 1.1627617, -0.625172, 1.1022606, -0.6162425, -1.5097779, -1.0580451,
            -1.5458653, -1.1895316, -1.4934905, -1.0902058, -1.4101112, -1.0898948, 1.1384561,
            -0.4323542, 1.1707942, -0.463157, 1.2016466, -0.4931739, 1.2233546, -0.5998499,
            -1.4459158, -1.0401237, -1.4891447, -1.052_28, -1.5297909, -1.0634773, -1.5070279,
            -1.1823488, 1.0742271, -0.6647949, 1.1034017, -0.6975005, 1.0761888, -0.5535241,
            1.1090837, -0.5885147, -1.3681799, -1.0231934, -1.4095528, -1.0313274, -1.4497037,
            -1.0770869, -1.4980699, -1.0888655, 1.1155397, -0.6536236, 1.059104, -0.6476738,
            1.089016, -0.6813498, 1.0931652, -0.6292816, -1.421653, -1.0222781, -1.3464125,
            -1.0186204, -1.3892784, -1.0274551, -1.4346372, -1.0570505,
        ],
        &[
            1.0488497, -0.7916248, 1.0849941, -0.8289802, 1.0437074, -0.6416848, 1.0818841,
            -0.6868969, -1.4875143, -1.247672, -1.5366617, -1.2602682, -1.5883403, -1.3175371,
            -1.6491365, -1.3368909, 1.0684855, -0.7600158, 1.0309405, -0.7703538, 1.0669415,
            -0.8109726, 1.065026, -0.745671, -1.5230156, -1.230002, -1.4605889, -1.240158,
            -1.5129288, -1.2545228, -1.5714285, -1.2944732,
        ],
    ];
    for (case, expected) in references.into_iter().enumerate() {
        let far = case >= 2;
        let image = case == 1;
        let f = if far { 4 } else { 2 };
        let width = if far { 8 } else { 4 };
        let extent = [f, 4, width];
        let model = if far {
            VideoDenoiser::AnyFlowFar {
                extent,
                last_only: case == 3,
            }
        } else {
            VideoDenoiser::AnyFlow { extent }
        };
        let root = fixture(model, 2, image);
        let dir = root.path().join("transformer");
        let build = || {
            model.import(
                &dir,
                1,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build()?;
        assert_eq!(
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Attention")
                .count(),
            if far { 8 } else { 4 }
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        for change in 0..if case == 2 { 2 } else { 1 } {
            let mut x = values(f * 8 * width);
            if change == 1 {
                for v in &mut x[3 * 8 * width..] {
                    *v += 2.;
                }
            }
            let mut req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input(
                "sample",
                Tensor::from_slice_f32(&x, &[1, f as i64, 2, 4, width as i64])?,
            )
            .with_input(
                "timestep",
                Tensor::from_slice_f32(&[3.51, 0.6, 4., 0.3][..f], &[1, f as i64])?,
            )
            .with_input(
                "r_timestep",
                Tensor::from_slice_f32(&[0.71, 0.1, 0.9, 0.29][..f], &[1, f as i64])?,
            )
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(30), &[1, 3, 10])?,
            );
            if image {
                req = req.with_input(
                    "encoder_hidden_states_image",
                    Tensor::from_slice_f32(&values(24), &[1, 2, 12])?,
                );
            }
            let result = engine.run_pipeline_outputs(req)?;
            let y = result.aggregate("noise_pred").unwrap();
            assert_eq!(
                y.shape(),
                [1, (expected.len() / (4 * width)) as i64, 1, 4, width as i64]
            );
            let y = y.to_vec_f32()?;
            let end = if change == 1 { 8 * width } else { y.len() };
            comparisons.compare(
                &y[..end],
                &expected[..end],
                4e-5,
                format_args!("case {case} change {change}"),
            );
        }
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        for (key, v) in [
            ("deltatime_type", json!("other")),
            ("chunk_partition", json!([1, 0, 3])),
            ("compressed_patch_size", json!([1, 3, 3])),
        ] {
            let mut bad = cfg.clone();
            bad[key] = v;
            write(&dir, "config.json", bad);
            assert!(build().is_err(), "{key}");
        }
    }
    comparisons.finish()
}

// Diffusers 0fe91f03 CPU, two blocks. The per-head case uses the same
// time and full cross-attention for history and current rows.
#[test]
fn helios_multiscale_history_and_key_amplification() -> Result<()> {
    let mut comparisons = References::default();
    for (gain, expected) in [
        (
            None,
            [
                -1.355166, 1.241747, -1.470928, 1.491813, 1.664796, 1.087978, 1.680323, 1.126291,
                -1.3536, 1.329784, -1.350834, 1.344411, 1.424899, 1.187426, 1.379584, 1.147813,
                -1.303856, 1.306553, -1.337086, 1.189651, 1.583426, 1.056592, 1.712119, 1.128751,
                -1.420635, 1.421046, -1.350411, 1.316539, 1.561535, 1.170181, 1.442554, 1.20165,
            ],
        ),
        (
            Some(2),
            [
                -1.35385, 1.273958, -1.4735, 1.524741, 1.692432, 1.09532, 1.713764, 1.137071,
                -1.356265, 1.363809, -1.355989, 1.378292, 1.456073, 1.202459, 1.414085, 1.16528,
                -1.306661, 1.342828, -1.337923, 1.220387, 1.615639, 1.069337, 1.74381, 1.13974,
                -1.423002, 1.456479, -1.351394, 1.346506, 1.593359, 1.185046, 1.472463, 1.214155,
            ],
        ),
        (
            Some(1),
            [
                -1.355016, 1.244009, -1.470231, 1.490133, 1.662, 1.089745, 1.67885, 1.126724,
                -1.353239, 1.331674, -1.35045, 1.344052, 1.424299, 1.190143, 1.380166, 1.150096,
                -1.30382, 1.308952, -1.33612, 1.188888, 1.581156, 1.058531, 1.71001, 1.129891,
                -1.419919, 1.423455, -1.349688, 1.316717, 1.560444, 1.172978, 1.442631, 1.203518,
            ],
        ),
    ] {
        let model = VideoDenoiser::Helios {
            extent: [2, 4, 4],
            indices: [&[8, 9], &[0], &[6, 7], &[2, 3, 5]],
        };
        let root = checkpoint(model, 2, false, gain);
        let dir = root.path().join("transformer");
        let build = |variant: VideoDenoiser| {
            variant.import(
                &dir,
                1,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        assert!(
            build(VideoDenoiser::Helios {
                extent: [2, 4, 4],
                indices: [&[8], &[0], &[6, 7], &[2, 3, 5]]
            })
            .is_err()
        );
        let graph = build(model)?;
        // Eight current queries still see all six history keys in the last block.
        assert!(
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == "Attention")
                .any(|n| {
                    let mut lengths = n.input_values().map(|id| {
                        graph
                            .graph
                            .value(id)
                            .shape()
                            .get(2)
                            .and_then(|d| d.as_static())
                    });
                    lengths.next() == Some(Some(8))
                        && lengths.next() == Some(Some(14))
                        && lengths.next() == Some(Some(14))
                })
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
        for (name, frames) in [
            ("latents_history_short", 1),
            ("latents_history_mid", 2),
            ("latents_history_long", 3),
        ] {
            req = req.with_input(
                name,
                Tensor::from_slice_f32(&values(frames * 32), &[1, 2, frames as i64, 4, 4])?,
            );
        }
        let result = engine.run_pipeline_outputs(req)?;
        let y = result.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), [1, 1, 2, 4, 4]);
        comparisons.compare(
            &y.to_vec_f32()?,
            &expected,
            5e-5,
            format_args!("gain {gain:?}"),
        );
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        for (key, value) in [
            ("rope_dim", json!([4, 3, 1])),
            ("history_scale_mode", json!("unknown")),
            ("has_multi_term_memory_patch", json!(false)),
        ] {
            let mut invalid = cfg.clone();
            invalid[key] = value;
            write(root.path(), "transformer/config.json", invalid);
            assert!(build(model).is_err(), "{key}");
        }
    }
    comparisons.finish()
}
