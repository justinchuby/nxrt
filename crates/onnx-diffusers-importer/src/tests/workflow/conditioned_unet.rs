//! Diffusers 0fe91f03 eval, every state_dict entry (including PE buffers)
//! filled with distinct_weights. Exercise both projection types and mid paths.
use super::*;
use refiners::{TensorWriter, linear};

fn pair(t: &mut TensorWriter<'_>, n: &str, shape: &[usize]) {
    t(&format!("{n}.weight"), shape);
    t(&format!("{n}.bias"), &shape[..1]);
}
fn attention(t: &mut TensorWriter<'_>, n: &str, motion: bool, affine: bool, context: usize) {
    pair(t, &format!("{n}.norm"), &[32]);
    for k in ["proj_in", "proj_out"] {
        pair(
            t,
            &format!("{n}.{k}"),
            if affine || motion {
                &[32, 32]
            } else {
                &[32, 32, 1, 1]
            },
        );
    }
    block(t, &format!("{n}.transformer_blocks.0"), motion, context);
}
fn block(t: &mut TensorWriter<'_>, b: &str, motion: bool, context: usize) {
    if motion {
        t(&format!("{b}.pos_embed.pe"), &[1, 5, 32]);
    }
    for j in 1..=3 {
        pair(t, &format!("{b}.norm{j}"), &[32]);
    }
    for j in 1..=2 {
        let a = format!("{b}.attn{j}");
        for k in ["q", "k", "v"] {
            let d = if j == 2 && k != "q" { context } else { 32 };
            t(&format!("{a}.to_{k}.weight"), &[32, d]);
        }
        linear(t, &format!("{a}.to_out.0"), 32, 32);
    }
    linear(t, &format!("{b}.ff.net.0.proj"), 32, 256);
    linear(t, &format!("{b}.ff.net.2"), 128, 32);
}
enum Profile {
    Pipeline(bool),
    Motion,
    Video,
    Audio,
}
fn weights(t: &mut TensorWriter<'_>, affine: bool, profile: Profile) {
    let svd = matches!(profile, Profile::Video);
    let pipeline = matches!(profile, Profile::Pipeline(_));
    let xl = matches!(profile, Profile::Pipeline(true));
    let channels = if pipeline { 4 } else { 2 };
    if svd || xl {
        linear(t, "add_embedding.linear_1", if xl { 40 } else { 24 }, 128);
        linear(t, "add_embedding.linear_2", 128, 128);
    }
    pair(t, "conv_in", &[32, if svd { 4 } else { channels }, 3, 3]);
    pair(t, "conv_norm_out", &[32]);
    pair(t, "conv_out", &[channels, 32, 3, 3]);
    linear(t, "time_embedding.linear_1", 32, 128);
    linear(t, "time_embedding.linear_2", 128, 128);
    for k in ["up", "down"] {
        pair(
            t,
            &format!("{k}_blocks.0.{k}samplers.0.conv"),
            &[32, 32, 3, 3],
        );
    }
    for (n, cross) in [
        ("down_blocks.0", true),
        ("down_blocks.1", false),
        ("mid_block", true),
        ("up_blocks.0", false),
        ("up_blocks.1", true),
    ] {
        let up = n.starts_with("up");
        let d = if up { 64 } else { 32 };
        for k in 0..if n.starts_with("down") { 1 } else { 2 } {
            let r = format!("{n}.resnets.{k}");
            let r = if svd {
                t(&format!("{r}.time_mixer.mix_factor"), &[1]);
                let u = format!("{r}.temporal_res_block");
                for j in 1..=2 {
                    pair(t, &format!("{u}.norm{j}"), &[32]);
                    pair(t, &format!("{u}.conv{j}"), &[32, 32, 3, 1, 1]);
                }
                linear(t, &format!("{u}.time_emb_proj"), 128, 32);
                format!("{r}.spatial_res_block")
            } else {
                r
            };
            pair(t, &format!("{r}.norm1"), &[d]);
            pair(t, &format!("{r}.norm2"), &[32]);
            pair(t, &format!("{r}.conv1"), &[32, d, 3, 3]);
            pair(t, &format!("{r}.conv2"), &[32, 32, 3, 3]);
            linear(t, &format!("{r}.time_emb_proj"), 128, 32);
            if up {
                pair(t, &format!("{r}.conv_shortcut"), &[32, 64, 1, 1]);
            }
            if n == "mid_block" && k == 1 {
                continue;
            }
            if matches!(profile, Profile::Audio) {
                if cross {
                    // Independent of the importer, write the upstream flattened order.
                    let widths: &[usize] = match (affine, n == "mid_block") {
                        (false, false) | (true, true) => &[32, 6, 8],
                        (false, true) => &[32, 6, 32, 8],
                        (true, false) => &[6, 6, 32, 8],
                    };
                    for (slot, &width) in widths.iter().enumerate() {
                        attention(
                            t,
                            &format!("{n}.attentions.{}", k * widths.len() + slot),
                            false,
                            affine,
                            width,
                        );
                    }
                }
                continue;
            }
            if cross {
                attention(
                    t,
                    &format!("{n}.attentions.{k}"),
                    false,
                    affine,
                    if xl {
                        24
                    } else if pipeline {
                        8
                    } else {
                        6
                    },
                );
            }
            if svd && cross {
                let a = format!("{n}.attentions.{k}");
                t(&format!("{a}.time_mixer.mix_factor"), &[1]);
                linear(t, &format!("{a}.time_pos_embed.linear_1"), 32, 128);
                linear(t, &format!("{a}.time_pos_embed.linear_2"), 128, 32);
                let b = format!("{a}.temporal_transformer_blocks.0");
                pair(t, &format!("{b}.norm_in"), &[32]);
                linear(t, &format!("{b}.ff_in.net.0.proj"), 32, 256);
                linear(t, &format!("{b}.ff_in.net.2"), 128, 32);
                block(t, &b, false, 6);
            }
            if !svd && (n != "mid_block" || !affine) {
                attention(t, &format!("{n}.motion_modules.{k}"), true, affine, 32);
            }
        }
    }
}

fn video_cases(references: [&[f32]; 2]) -> impl Iterator<Item = (usize, &[f32], VideoCompute)> {
    references
        .into_iter()
        .enumerate()
        .flat_map(|(case, expected)| {
            [VideoCompute::Float32, VideoCompute::Checkpoint]
                .map(move |compute| (case, expected, compute))
        })
}

fn check_video_prediction(
    comparisons: &mut References,
    actual: &[f32],
    expected: &[f32],
    compute: VideoCompute,
    case: usize,
) {
    assert_eq!(actual.len(), expected.len());
    let mut error = 0.;
    let mut energy = 0.;
    if matches!(compute, VideoCompute::Float32) {
        comparisons.compare(actual, expected, 5e-5, format_args!("{case}"));
    }
    for (a, e) in actual.iter().zip(expected) {
        error += (a - e).powi(2);
        energy += e.powi(2);
    }
    // Compare the complete lower precision prediction against the same
    // FP32 reference, including outputs close to zero.
    let relative = (error / energy).sqrt();
    let limit = if case == 0 { 0.005 } else { 0.04 };
    assert!(relative < limit, "{case}: relative error {relative}");
}

fn check_video_weights(model: &UnetGraph, compute: VideoCompute) {
    // The first spatial convolution should read the original weight
    // directly only when the graph uses the checkpoint precision.
    let g = &model.graph;
    let conv = g.nodes().values().find(|n| n.op_type == "Conv").unwrap();
    let w = conv.inputs()[1].unwrap();
    assert_eq!(
        g.initializers().contains_key(&w),
        matches!(compute, VideoCompute::Checkpoint)
    );
}

fn motion_config(affine: bool) -> Value {
    let mut config = json!({
        "_class_name": "UNetMotionModel",
        "_diffusers_version": "0.44.0.dev0",
        "act_fn": "silu",
        "addition_embed_type": null,
        "addition_time_embed_dim": null,
        "block_out_channels": [32, 32],
        "cross_attention_dim": 6,
        "down_block_types": ["CrossAttnDownBlockMotion", "DownBlockMotion"],
        "downsample_padding": 1,
        "encoder_hid_dim": null,
        "encoder_hid_dim_type": null,
        "in_channels": 2,
        "layers_per_block": 1,
        "mid_block_layers": 1,
        "mid_block_scale_factor": 1,
        "motion_max_seq_length": 5,
        "motion_num_attention_heads": 2,
        "norm_eps": 1e-05,
        "norm_num_groups": 32,
        "num_attention_heads": 4,
        "out_channels": 2,
        "projection_class_embeddings_input_dim": null,
        "reverse_motion_num_attention_heads": null,
        "reverse_temporal_transformer_layers_per_block": null,
        "reverse_transformer_layers_per_block": null,
        "sample_size": null,
        "temporal_transformer_layers_per_block": 1,
        "temporal_transformer_layers_per_mid_block": 1,
        "time_cond_proj_dim": null,
        "transformer_layers_per_block": 1,
        "transformer_layers_per_mid_block": null,
        "up_block_types": ["UpBlockMotion", "CrossAttnUpBlockMotion"],
        "use_linear_projection": false,
        "use_motion_mid_block": true
    });
    config["use_linear_projection"] = json!(affine);
    config["use_motion_mid_block"] = json!(!affine);
    config
}

#[test]
fn motion_text_to_rgb() -> Result<()> {
    render_clip(None, false)?;
    render_clip(Some(2.), false)
}

#[test]
fn motion_xl_text_to_rgb() -> Result<()> {
    render_clip(None, true)?;
    render_clip(Some(2.), true)
}

// Diffusers 0.35.2 UNetMotionModel, two guidance groups with distinct
// projected text, three frames each. Sample the first three predictions
// of every frame after flattening [group, frame] in negative-first order.
fn check_xl_motion_prediction(path: &Path, dir: &Path) -> Result<()> {
    let base = inspect_diffusers(path, Limits::default())?;
    let video = VideoUnet {
        compute: VideoCompute::Checkpoint,
        batch: 2,
        frames: 3,
        height: 2,
        width: 4,
        tokens: 3,
    };
    let (model, _) = video.motion_frames(
        dir,
        &media_options(NoiseInput::Supplied, 3, 2),
        Arc::new(Admission),
        &base,
        true,
    )?;
    let tmp = tempdir()?;
    let mut engine = package(tmp.path(), model.into_transformer()?)?;
    let mut pooled = Vec::new();
    for group in values(32).chunks_exact(16) {
        pooled.extend(group.repeat(3));
    }
    let request =
        PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
            .with_input(
                "sample",
                Tensor::from_slice_f32(&values(192), &[6, 4, 2, 4])?,
            )
            .with_input("timestep", Tensor::from_slice_f32(&[12.; 3], &[3])?)
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(432), &[6, 3, 24])?,
            )
            .with_input("text_embeds", Tensor::from_slice_f32(&pooled, &[6, 16])?)
            .with_input(
                "time_ids",
                Tensor::from_slice_f32(&[4., 8., 0., 0., 4., 8.].repeat(6), &[6, 6])?,
            );
    let outputs = engine.run_pipeline_outputs(request)?;
    let y = outputs.aggregate("noise_pred").unwrap();
    assert_eq!(y.shape(), [6, 4, 2, 4]);
    let expected = [
        [0.03337429, -0.11492449, -0.33221224],
        [-0.07713666, -0.10513919, -0.28435627],
        [-0.00175481, -0.11075292, -0.32228184],
        [0.04323189, -0.09011669, -0.34315175],
        [-0.04543864, -0.09439365, -0.2969312],
        [-0.03226333, -0.1338199, -0.2888966],
    ];
    for (row, reference) in y.to_vec_f32()?.chunks_exact(32).zip(expected) {
        for (&a, b) in row.iter().zip(reference) {
            assert!((a - b).abs() < 2e-5, "{a} vs {b}");
        }
    }
    Ok(())
}

fn render_clip(guidance: Option<f32>, xl: bool) -> Result<()> {
    let root = snapshot(xl);
    let path = root.path();
    write_clip_tokenizers(path)?;
    if xl && guidance.is_some() {
        // Match the SDXL beta adapter recipe. The complete checkpoint
        // case above still exercises the base Euler scheduler.
        let mut index: Value = read_json(&path.join("model_index.json"), Limits::default())?;
        index["scheduler"] = json!(["diffusers", "DDIMScheduler"]);
        write(path, "model_index.json", index);
        let file = "scheduler/scheduler_config.json";
        let mut cfg: Value = read_json(&path.join(file), Limits::default())?;
        cfg["_class_name"] = json!("DDIMScheduler");
        cfg["timestep_spacing"] = json!("linspace");
        cfg["beta_schedule"] = json!("linear");
        write(path, file, cfg);
    }
    let checked = guidance.is_some() && !xl;
    if checked {
        checker::install(path, 1., 1.)?;
    }
    let dir = path.join("motion");
    let mut config = motion_config(false);
    config["in_channels"] = json!(4);
    config["out_channels"] = json!(4);
    config["cross_attention_dim"] = json!(if xl { 24 } else { 8 });
    if xl {
        config["addition_embed_type"] = json!("text_time");
        config["addition_time_embed_dim"] = json!(4);
        config["projection_class_embeddings_input_dim"] = json!(40);
    }
    write(&dir, "config.json", config);
    let file = "diffusion_pytorch_model.safetensors";
    named_weights(&dir.join(file), "F32", distinct_weights, |t| {
        weights(t, false, Profile::Pipeline(xl))
    });
    let adapter = path.join("adapter");
    let split = guidance.is_some();
    if split {
        let base = path.join("unet");
        let mut base_config: Value = read_json(&base.join("config.json"), Limits::default())?;
        base_config["block_out_channels"] = json!([32, 32]);
        base_config["attention_head_dim"] = json!(4);
        base_config["norm_num_groups"] = json!(32);
        base_config["use_linear_projection"] = json!(false);
        base_config["transformer_layers_per_block"] = json!(1);
        write(&base, "config.json", base_config);
        write(
            &adapter,
            "config.json",
            json!({
                "_class_name":"MotionAdapter", "block_out_channels":[32,32],
                "motion_layers_per_block":1, "motion_num_attention_heads":2,
                "motion_norm_num_groups":32, "motion_max_seq_length":5, "use_motion_mid_block":true
            }),
        );
        for (root, temporal) in [(&base, false), (&adapter, true)] {
            named_weights(&root.join(file), "F32", distinct_weights, |t| {
                weights(
                    &mut |key, shape| {
                        if key.contains(".motion_modules.") == temporal {
                            t(key, shape);
                        }
                    },
                    false,
                    Profile::Pipeline(xl),
                )
            });
        }
    } else {
        // A complete motion checkpoint does not need the base UNet weights.
        fs::remove_file(path.join("unet").join(file))?;
    }
    let export = |noise, frames, h, w, guidance| {
        let mut options = media_options(noise, frames, 2);
        options.max_output_pixels = 256;
        options.latent_height = Some(h);
        options.latent_width = Some(w);
        options.guidance_scale = guidance;
        import_animatediff(
            path,
            if split && !matches!(noise, NoiseInput::Philox) {
                &adapter
            } else {
                &dir
            },
            VideoCompute::Checkpoint,
            Arc::new(Admission),
            options,
        )
    };
    let build = |frames| export(NoiseInput::Supplied, frames, 2, 4, guidance);
    assert!(build(1).is_err());
    assert!(build(6).is_err());
    if split {
        let config: Value = read_json(&adapter.join("config.json"), Limits::default())?;
        for (key, bad) in [
            ("block_out_channels", json!([32, 64])),
            ("motion_layers_per_block", json!(2)),
            ("motion_norm_num_groups", json!(8)),
            ("conv_in_channels", json!(9)),
            ("motion_num_attention_heads", json!(3)),
            ("unrecognized_field", json!(true)),
        ] {
            let mut incompatible = config.clone();
            incompatible[key] = bad;
            write(&adapter, "config.json", incompatible);
            assert!(build(3).is_err(), "{key}");
        }
        write(&adapter, "config.json", config);
    }
    if xl && !split {
        check_xl_motion_prediction(path, &dir)?;
        let original: Value = read_json(&dir.join("config.json"), Limits::default())?;
        let mut invalid = original.clone();
        invalid["projection_class_embeddings_input_dim"] = json!(39);
        write(&dir, "config.json", invalid);
        assert!(build(3).is_err());
        write(&dir, "config.json", original);
    }
    let model = build(3)?;
    let output = &model
        .metadata()
        .unwrap()
        .pipeline
        .as_ref()
        .unwrap()
        .workflow
        .outputs["image"];
    assert_eq!(output.role, nxrt_metadata::WorkflowOutputRole::Video);
    let mut engine = if split {
        let bundle = path.join("bundle");
        WorkflowPackage::from_assembly(&model)?.write(
            &bundle,
            ModelFormat::Binary,
            WeightExport::ByName,
        )?;
        isolation::bind_weights(
            path,
            &bundle,
            if xl {
                Pipeline::StableDiffusionXLPipeline
            } else {
                Pipeline::StableDiffusionPipeline
            },
            ModelFormat::Binary,
        )?;
        open_engine(&bundle)?
    } else {
        package(path, model)?
    };
    let seeded = || -> Result<_> {
        Ok(
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())))
                .with_input(
                    "seed",
                    Tensor::from_raw_bytes(
                        42u64.to_le_bytes().to_vec(),
                        &[],
                        nxrt_model_io::DataType::Uint64,
                    )?,
                ),
        )
    };
    let initial = engine
        .run_pipeline_outputs(seeded()?)?
        .aggregate("image")
        .unwrap()
        .to_vec_f32()?;
    let scalar = |n| Tensor::from_slice_i64(&[n], &[]);
    check_video_edit(
        export(NoiseInput::ImageEdit { strength: 0.5 }, 3, 2, 4, guidance)?,
        seeded,
        &initial,
        [4, 2, 4],
    )?;
    // Compare both CFG branches against separately exported static clip layouts.
    for (frames, h, w, scale) in [(2, 4, 2, Some(2.)), (5, 2, 4, None)] {
        let request = seeded()?
            .with_input("batch", scalar(frames)?)
            .with_input("height", scalar(h * 2)?)
            .with_input("width", scalar(w * 2)?)
            .with_input(
                "guidance_scale",
                Tensor::from_slice_f32(&[scale.unwrap_or(1.)], &[])?,
            );
        let outputs = engine.run_pipeline_outputs(request)?;
        // Keep temporal attention joint and bound spatial working memory
        // independently of the requested clip length.
        let calls = engine.component_invocations();
        assert_eq!(calls["latent_rows"], frames as u64);
        assert_eq!(calls["vae"], frames as u64);
        assert_eq!(calls["pixels"], frames as u64);
        if checked {
            assert_eq!(calls["checker"], frames as u64);
            assert_eq!(
                outputs.aggregate("flagged").unwrap().to_vec_bool()?,
                vec![false; frames as usize]
            );
        }
        let video = outputs.aggregate("image").unwrap();
        assert_eq!(video.shape(), [frames, 3, h * 2, w * 2]);
        let fixed = export(
            NoiseInput::Philox,
            frames as usize,
            h as usize,
            w as usize,
            scale,
        )?;
        let tmp = tempdir()?;
        let mut reference = package(tmp.path(), fixed)?;
        let words = PhiloxSeed::new(42)
            .root()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let request =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())))
                .with_input(
                    "stream",
                    Tensor::from_raw_bytes(words, &[6], nxrt_model_io::DataType::Uint32)?,
                );
        let expected = reference.run_pipeline_outputs(request)?;
        let expected = expected.aggregate("image").unwrap();
        assert_eq!(video.shape(), expected.shape());
        for (a, b) in video.to_vec_f32()?.iter().zip(expected.to_vec_f32()?) {
            assert!((a - b).abs() < 2e-5, "frame count {frames}: {a} vs {b}");
        }
    }
    let select = |n| -> Result<_> {
        Ok(seeded()?
            .with_input("batch", scalar(5)?)
            .with_input("output_frames", scalar(n)?))
    };
    let full = engine.run_pipeline_outputs(select(5)?)?;
    let full = full.aggregate("image").unwrap().to_vec_f32()?;
    let few = engine.run_pipeline_outputs(select(4)?)?;
    let calls = engine.component_invocations();
    assert_eq!(calls["vae"], 4);
    if checked {
        assert_eq!(calls["checker"], 4);
        assert_eq!(few.aggregate("flagged").unwrap().shape(), [4]);
    }
    let row = full.len() / 5;
    let pixels = few.aggregate("image").unwrap().to_vec_f32()?;
    assert_eq!(pixels.len(), row * 4);
    for (i, j) in [0, 1, 3, 4].into_iter().enumerate() {
        assert_eq!(pixels[i * row..(i + 1) * row], full[j * row..(j + 1) * row]);
    }
    for (size, batches) in [(1, 4), (2, 2), (3, 2), (5, 1)] {
        let out = engine
            .run_pipeline_outputs(select(4)?.with_input("decode_batch_size", scalar(size)?))?;
        let calls = engine.component_invocations();
        for stage in ["latent_rows", "vae", "pixels"] {
            assert_eq!(calls[stage], batches, "{stage} at decode batch size {size}");
        }
        if checked {
            assert_eq!(calls["checker"], batches);
        }
        assert_eq!(out.aggregate("image").unwrap().to_vec_f32()?, pixels);
        if checked {
            assert_eq!(
                out.aggregate("flagged").unwrap().to_vec_bool()?,
                vec![false; 4]
            );
        }
    }
    for size in [i64::MIN, 0, 6, i64::MAX] {
        assert!(
            engine
                .run_pipeline_outputs(select(4)?.with_input("decode_batch_size", scalar(size)?))
                .is_err()
        );
    }
    for n in [i64::MIN, 0, 1, 6, i64::MAX] {
        assert!(engine.run_pipeline_outputs(select(n)?).is_err());
    }
    for n in [1, 6, i64::MAX] {
        assert!(
            engine
                .run_pipeline_outputs(seeded()?.with_input("batch", scalar(n)?))
                .is_err()
        );
    }
    let supplied = || -> Result<_> {
        Ok(
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())))
                .with_input("noise", Tensor::from_slice_f32(&values(64), &[2, 4, 2, 4])?),
        )
    };
    assert_eq!(
        engine
            .run_pipeline_outputs(supplied()?)?
            .aggregate("image")
            .unwrap()
            .shape(),
        [2, 3, 4, 8]
    );
    assert!(
        engine
            .run_pipeline_outputs(supplied()?.with_input("batch", scalar(3)?))
            .is_err()
    );
    let mut render = |noise: &[f32]| -> Result<Vec<f32>> {
        let request =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::Text("ab".into())))
                .with_input("noise", Tensor::from_slice_f32(noise, &[3, 4, 2, 4])?);
        let outputs = engine.run_pipeline_outputs(request)?;
        let video = outputs.aggregate("image").unwrap();
        assert_eq!(video.shape(), [3, 3, 4, 8]);
        let pixels = video.to_vec_f32()?;
        assert!(pixels.iter().all(|v| (0.0..=1.).contains(v)));
        Ok(pixels)
    };
    let mut noise = values(96);
    let first = render(&noise)?;
    assert_eq!(first, render(&noise)?);
    noise[64..].reverse();
    let changed = render(&noise)?;
    assert_ne!(
        &first[..96],
        &changed[..96],
        "motion attention should couple frames"
    );
    assert_eq!(
        initial,
        engine
            .run_pipeline_outputs(seeded()?)?
            .aggregate("image")
            .unwrap()
            .to_vec_f32()?
    );
    if !split {
        // Repackage the same complete motion checkpoint as save_pretrained.
        // No separate adapter weights are needed, even when declared.
        let mut index: Value = read_json(&path.join("model_index.json"), Limits::default())?;
        index["_class_name"] = json!(if xl {
            "AnimateDiffSDXLPipeline"
        } else {
            "AnimateDiffPipeline"
        });
        index["motion_adapter"] = json!(["diffusers", "MotionAdapter"]);
        write(path, "model_index.json", index.clone());
        let saved = |noise| {
            let mut options = media_options(noise, 3, 2);
            options.latent_height = Some(2);
            options.latent_width = Some(4);
            options.guidance_scale = Some(1.);
            import_diffusers(path, Arc::new(Admission), options)
        };
        assert!(saved(NoiseInput::Supplied).is_err());
        for name in [file, "config.json"] {
            fs::copy(dir.join(name), path.join("unet").join(name))?;
        }
        index["unet"] = json!(["diffusers", "UNetMotionModel"]);
        write(path, "model_index.json", index.clone());
        assert!(build(3).is_err(), "cannot add motion twice");
        let tmp = tempdir()?;
        let mut loaded = package(tmp.path(), saved(NoiseInput::Supplied)?)?;
        let output = loaded.run_pipeline_outputs(seeded()?)?;
        assert_eq!(output.aggregate("image").unwrap().to_vec_f32()?, initial);
        let edit = if xl {
            NoiseInput::ImageEdit { strength: 0.8 }
        } else {
            index["_class_name"] = json!("AnimateDiffVideoToVideoPipeline");
            write(path, "model_index.json", index.clone());
            assert!(saved(NoiseInput::Philox).is_err());
            NoiseInput::Supplied
        };
        check_video_edit(saved(edit)?, seeded, &initial, [4, 2, 4])?;
        index["motion_adapter"] = json!(["diffusers", "UnknownAdapter"]);
        write(path, "model_index.json", index);
        assert!(saved(edit).is_err());
    }
    Ok(())
}

#[test]
fn motion_prediction() -> Result<()> {
    let mut comparisons = References::default();
    let references: [&[f32]; 2] = [
        &[
            -0.017186, -0.103325, -0.30702, -0.635396, -0.790065, -1.041407, -0.985695, -0.91413,
            0.035967, -0.115628, -0.348767, -0.654049, -0.749445, -1.014511, -0.952949, -0.875016,
            -0.130181, -0.187523, -0.220112, -0.492174, -0.840687, -1.035611, -1.040209, -0.939933,
            0.116218, 0.358906, 0.27947, 0.108121, -0.001798, -0.091301, -0.294996, -0.610876,
            0.14591, 0.372657, 0.247306, 0.065516, 0.051356, -0.103604, -0.336743, -0.629528,
            0.096879, 0.284894, 0.271613, 0.172777, -0.114793, -0.175499, -0.208088, -0.467653,
        ],
        &[
            -0.045159, -0.101634, -0.278618, -0.609864, -0.788672, -1.025325, -0.995717, -0.945105,
            0.007659, -0.114008, -0.317023, -0.628057, -0.758455, -1.007708, -0.975237, -0.912969,
            -0.118707, -0.172977, -0.224448, -0.501989, -0.839855, -1.0317, -1.040405, -0.961173,
            0.097647, 0.349277, 0.296887, 0.129894, -0.029771, -0.08961, -0.266594, -0.585343,
            0.12451, 0.360826, 0.26848, 0.091052, 0.023047, -0.101984, -0.304999, -0.603536,
            0.080119, 0.290797, 0.290816, 0.17752, -0.103319, -0.160953, -0.212424, -0.477468,
            -0.01739, -0.122875, -0.306018, -0.601354, -0.779259, -1.019871, -0.982679, -0.922253,
            -0.068228, -0.134141, -0.264872, -0.566935, -0.817627, -1.021126, -1.001227, -0.947154,
            -0.017803, -0.108507, -0.297658, -0.623614, -0.772926, -1.016252, -0.982239, -0.927658,
            0.100445, 0.348422, 0.27362, 0.119207, -0.002002, -0.110851, -0.293995, -0.576833,
            0.086782, 0.321077, 0.288844, 0.150243, -0.052839, -0.122117, -0.252848, -0.542414,
            0.105218, 0.355453, 0.290531, 0.10931, -0.002415, -0.096483, -0.285634, -0.599093,
        ],
    ];
    for (case, expected, compute) in video_cases(references) {
        let affine = case == 1;
        let batch = case + 1;
        let b = batch as i64;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let config = motion_config(affine);
        write(&dir, "config.json", config.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            ["F16", "BF16"][case],
            distinct_weights,
            |t| weights(t, affine, Profile::Motion),
        );
        let build = |frames| {
            VideoUnet {
                compute,
                frames,
                batch,
                tokens: 2,
                height: 2,
                width: 4,
            }
            .import_motion(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build(3)?;
        check_video_weights(&graph, compute);
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(48 * batch), &[b, 2, 3, 2, 4])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[12., 50.][..batch], &[b])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(36 * batch), &[3 * b, 2, 6])?,
        );
        let output = engine.run_pipeline_outputs(req)?;
        let y = output.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[b, 2, 3, 2, 4]);
        check_video_prediction(&mut comparisons, &y.to_vec_f32()?, expected, compute, case);
        assert!(build(6).is_err());
        for (key, value) in [
            ("motion_num_attention_heads", 3),
            ("motion_max_seq_length", 4),
            ("temporal_transformer_layers_per_block", 2),
        ] {
            let mut bad = config.clone();
            bad[key] = json!(value);
            write(&dir, "config.json", bad);
            assert!(build(3).is_err(), "{key}");
        }
    }
    comparisons.finish()
}

#[test]
fn spatio_temporal_prediction() -> Result<()> {
    let mut comparisons = References::default();
    let references: [&[f32]; 2] = [
        &[
            -0.151975, -0.224028, -0.212574, -0.31978, -0.788849, -0.980384, -0.85298, -0.577334,
            -0.010834, 0.431367, 0.578573, 0.404118, -0.136587, -0.212004, -0.20055, -0.29526,
            -0.151133, -0.169045, -0.219371, -0.40621, -0.741039, -0.948073, -0.797687, -0.496243,
            0.019437, 0.509459, 0.510121, 0.310239, -0.135745, -0.157021, -0.207347, -0.381689,
            -0.050335, -0.184634, -0.362403, -0.516152, -0.487612, -0.59144, -0.500934, -0.389153,
            -0.029948, 0.450369, 0.523794, 0.276095, -0.034946, -0.17261, -0.350379, -0.491631,
        ],
        &[
            -0.151975, -0.224028, -0.212574, -0.319781, -0.788849, -0.980384, -0.85298, -0.577334,
            -0.010834, 0.431367, 0.578573, 0.404118, -0.136587, -0.212004, -0.20055, -0.29526,
            -0.151133, -0.169045, -0.219371, -0.406211, -0.741039, -0.948072, -0.797685, -0.496243,
            0.019437, 0.50946, 0.510121, 0.310238, -0.135745, -0.157021, -0.207347, -0.38169,
            -0.050334, -0.184634, -0.362403, -0.516152, -0.487611, -0.59144, -0.500933, -0.389152,
            -0.029947, 0.450369, 0.523794, 0.276095, -0.034946, -0.17261, -0.350379, -0.491631,
            -0.122472, -0.203562, -0.241715, -0.330468, -0.739872, -0.933117, -0.820133, -0.539968,
            0.021849, 0.505824, 0.592043, 0.402627, -0.107084, -0.191538, -0.229691, -0.305947,
            -0.144264, -0.159327, -0.316626, -0.496957, -0.595486, -0.744352, -0.610561, -0.390608,
            0.069176, 0.566774, 0.435143, 0.230719, -0.128875, -0.147303, -0.304602, -0.472436,
            -0.009159, -0.096568, -0.333988, -0.562775, -0.416776, -0.519542, -0.470325, -0.424389,
            0.002058, 0.505048, 0.521672, 0.232528, 0.006229, -0.084544, -0.321964, -0.538254,
        ],
    ];
    for (case, expected, compute) in video_cases(references) {
        let batch = case + 1;
        let b = batch as i64;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let config = json!({
            "_class_name": "UNetSpatioTemporalConditionModel",
            "_diffusers_version": "0.44.0.dev0",
            "addition_time_embed_dim": 8,
            "block_out_channels": [32, 32],
            "cross_attention_dim": 6,
            "down_block_types": ["CrossAttnDownBlockSpatioTemporal", "DownBlockSpatioTemporal"],
            "in_channels": 4,
            "layers_per_block": 1,
            "num_attention_heads": 4,
            "num_frames": 3,
            "out_channels": 2,
            "projection_class_embeddings_input_dim": 24,
            "sample_size": null,
            "transformer_layers_per_block": 1,
            "up_block_types": ["UpBlockSpatioTemporal", "CrossAttnUpBlockSpatioTemporal"]
        });
        write(&dir, "config.json", config.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            ["F16", "BF16"][case],
            distinct_weights,
            |t| weights(t, true, Profile::Video),
        );
        let build = || {
            VideoUnet {
                compute,
                frames: 3,
                batch,
                tokens: 2,
                height: 2,
                width: 4,
            }
            .import_spatio_temporal(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        let graph = build()?;
        // Only the batched time embedding needs broadcasting. Both spatial
        // and temporal attention consume one context sequence per clip.
        let count = |kind: &str| {
            graph
                .graph
                .nodes()
                .values()
                .filter(|n| n.op_type == kind)
                .count()
        };
        assert_eq!(count("Expand"), batch - 1);
        assert_eq!(count("Tile"), 0);
        assert_eq!(count("Attention"), 16);
        check_video_weights(&graph, compute);
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(96 * batch), &[b, 3, 4, 2, 4])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[12., 50.][..batch], &[b])?,
        )
        .with_input(
            "added_time_ids",
            Tensor::from_slice_f32(&[6., 127., 0.02, 8., 50., 0.1][..3 * batch], &[b, 3])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(12 * batch), &[b, 2, 6])?,
        );
        let output = engine.run_pipeline_outputs(req)?;
        let y = output.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[b, 3, 2, 2, 4]);
        check_video_prediction(&mut comparisons, &y.to_vec_f32()?, expected, compute, case);
        for (key, value) in [
            ("addition_time_embed_dim", 5),
            ("projection_class_embeddings_input_dim", 16),
            ("out_channels", 4),
            ("transformer_layers_per_block", 2),
        ] {
            let mut bad = config.clone();
            bad[key] = json!(value);
            write(&dir, "config.json", bad);
            assert!(build().is_err(), "{key}");
        }
    }
    comparisons.finish()
}

#[test]
fn independent_audio_contexts() -> Result<()> {
    let mut comparisons = References::default();
    let references: [&[f32]; 2] = [
        // The pipeline normally masks only the second stream.
        &[
            0.057697, -0.215413, -0.29848, -0.502843, -0.341719, -0.478445, -0.331491, -0.415445,
            0.158827, 0.471819, 0.419704, 0.098911, 0.073086, -0.20339, -0.286456, -0.478322,
        ],
        &[
            -0.000709, -0.221817, -0.364051, -0.524658, -0.455526, -0.532747, -0.276928, -0.317347,
            0.071477, 0.350846, 0.188819, -0.045487, 0.01468, -0.209793, -0.352027, -0.500137,
            -0.157853, -0.383611, -0.413558, -0.469647, -0.427939, -0.477421, -0.260927, -0.275833,
            0.142387, 0.315521, 0.012972, -0.094745, -0.142465, -0.371587, -0.401534, -0.445127,
        ],
    ];
    for (case, expected) in references.into_iter().enumerate() {
        let batch = case + 1;
        let b = batch as i64;
        let root = tempdir()?;
        let dir = root.path().join("transformer");
        let mut config = json!({
            "_class_name": "AudioLDM2UNet2DConditionModel",
            "act_fn": "silu",
            "attention_head_dim": 2,
            "block_out_channels": [32, 32],
            "class_embeddings_concat": false,
            "conv_in_kernel": 3,
            "conv_out_kernel": 3,
            "cross_attention_dim": [[null, 6, 8], [null, 6, null, 8]],
            "down_block_types": ["CrossAttnDownBlock2D", "DownBlock2D"],
            "downsample_padding": 1,
            "flip_sin_to_cos": true,
            "freq_shift": 0,
            "in_channels": 2,
            "layers_per_block": 1,
            "mid_block_scale_factor": 1,
            "mid_block_type": "UNetMidBlock2DCrossAttn",
            "norm_eps": 1e-05,
            "norm_num_groups": 32,
            "only_cross_attention": false,
            "out_channels": 2,
            "resnet_time_scale_shift": "default",
            "time_embedding_type": "positional",
            "transformer_layers_per_block": 1,
            "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D"],
            "upcast_attention": false,
            "use_linear_projection": false
        });
        if case == 1 {
            config["use_linear_projection"] = json!(true);
            config["cross_attention_dim"] = json!([[6, 6, null, 8], [null, 6, 8]]);
        }
        write(&dir, "config.json", config.clone());
        named_weights(
            &dir.join("diffusion_pytorch_model.safetensors"),
            ["F16", "BF16"][case],
            distinct_weights,
            |t| weights(t, case == 1, Profile::Audio),
        );
        let build = || {
            AudioUnet {
                batch,
                tokens: [2, 3],
                height: 2,
                width: 4,
            }
            .import(
                &dir,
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
            [26, 30][case]
        );
        let mut engine = package(root.path(), graph.into_transformer()?)?;
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(16 * batch), &[b, 2, 2, 4])?,
        )
        .with_input(
            "timestep",
            Tensor::from_slice_f32(&[12., 50.][..batch], &[b])?,
        )
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(12 * batch), &[b, 2, 6])?,
        )
        .with_input(
            "encoder_hidden_states_1",
            Tensor::from_slice_f32(&values(24 * batch), &[b, 3, 8])?,
        )
        .with_input(
            "encoder_attention_mask",
            Tensor::from_slice_f32(
                if case == 0 {
                    &[1., 1.]
                } else {
                    &[1., 0., 0., 1.]
                },
                &[b, 2],
            )?,
        )
        .with_input(
            "encoder_attention_mask_1",
            Tensor::from_slice_f32(&[1., 0., 1., 1., 1., 0.][..3 * batch], &[b, 3])?,
        );
        let output = engine.run_pipeline_outputs(req)?;
        let y = output.aggregate("noise_pred").unwrap();
        assert_eq!(y.shape(), &[b, 2, 2, 4]);
        comparisons.compare(&y.to_vec_f32()?, expected, 5e-5, format_args!("{case}"));
        for dims in [
            json!([[null, 6, 8], [null, 7, 8]]),
            json!([[null, 6], [null, 6]]),
            json!([[null, 6, 8, null, null], [null, 6, 8]]),
            json!([[null, 6, 9], [null, 6, 9]]),
        ] {
            config["cross_attention_dim"] = dims;
            write(&dir, "config.json", config.clone());
            assert!(build().is_err());
        }
    }
    comparisons.finish()
}
mod cascade;
mod kandinsky3;
mod lite;
