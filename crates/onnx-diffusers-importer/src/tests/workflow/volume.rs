use super::*;
use refiners::TensorWriter;
fn filter(t: &mut TensorWriter<'_>, name: &str, i: usize, o: usize, k: usize) {
    t(&format!("{name}.weight"), &[o, i, k, k, k]);
    t(&format!("{name}.bias"), &[o]);
}
fn modulation(t: &mut TensorWriter<'_>, name: &str, c: usize) {
    for p in ["weight", "bias"] {
        t(&format!("{name}.norm_layer.{p}"), &[c]);
    }
    for p in ["conv_y", "conv_b"] {
        filter(t, &format!("{name}.{p}.conv"), 2, c, 1);
    }
}
fn weights(t: &mut TensorWriter<'_>) {
    filter(t, "decoder.conv_in.conv", 2, 4, 3);
    for (prefix, i, o) in [
        ("mid_block", 4, 4),
        ("up_blocks.0", 4, 4),
        ("up_blocks.1", 4, 2),
    ] {
        for j in 0..2 {
            let n = format!("decoder.{prefix}.resnets.{j}");
            let input = if j == 0 { i } else { o };
            if input != o {
                filter(t, &format!("{n}.conv_shortcut"), input, o, 1);
            }
            for (l, c) in [(1, input), (2, o)] {
                modulation(t, &format!("{n}.norm{l}"), c);
                filter(t, &format!("{n}.conv{l}.conv"), c, o, 3);
            }
        }
    }
    t(
        "decoder.up_blocks.0.upsamplers.0.conv.weight",
        &[4, 4, 3, 3],
    );
    t("decoder.up_blocks.0.upsamplers.0.conv.bias", &[4]);
    modulation(t, "decoder.norm_out", 2);
    filter(t, "decoder.conv_out.conv", 2, 3, 3);
}

fn fixture(dir: &std::path::Path) -> serde_json::Value {
    let cfg = json!({"_class_name":"AutoencoderKLCogVideoX","act_fn":"silu","block_out_channels":[2,4],
 "down_block_types":["CogVideoXDownBlock3D","CogVideoXDownBlock3D"],"up_block_types":["CogVideoXUpBlock3D","CogVideoXUpBlock3D"],
 "latent_channels":2,"in_channels":3,"out_channels":3,"layers_per_block":1,"norm_num_groups":1,"norm_eps":1e-6,"force_upcast":true,
 "scaling_factor":1.1,"use_quant_conv":false,"use_post_quant_conv":false,"temporal_compression_ratio":2});
    write(dir, "config.json", cfg.clone());
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        |k, n| {
            let mut v = distinct_weights(k, n);
            if k.ends_with("norm_layer.weight") || k.ends_with("conv_y.conv.bias") {
                v.iter_mut().for_each(|x| *x += 1.);
            }
            if k.ends_with("weight") && !k.ends_with("norm_layer.weight") {
                v.iter_mut().for_each(|x| *x *= 0.25);
            }
            v
        },
        |t| weights(t),
    );
    cfg
}

#[test]
fn causal_video_decoder_matches_windowed_reference() -> Result<()> {
    let root = tempdir()?;
    let dir = root.path().join("vae");
    let mut cfg = fixture(&dir);
    let import = |t| {
        import_cogvideo_decoder(
            &dir,
            [t, 1, 2],
            Limits::default(),
            WeightLimits::default(),
            nxrt_mobius::builder::Limits {
                max_nodes: 10000,
                max_inline_bytes: 1000000,
            },
            Arc::new(Admission),
        )
    };
    // Diffusers 0.44.0 AutoencoderKLCogVideoX.decode, channel zero, pixel (0,1)
    // on every frame. Include both sides of each normalization boundary.
    for (t, reference) in [
        (1, &[-0.22205605f32][..]),
        (
            4,
            &[
                -0.22731984,
                -0.22731984,
                -0.22783649,
                -0.22253664,
                -0.23418751,
                -0.21651492,
                -0.24381848,
                -0.21295528,
            ],
        ),
        (
            5,
            &[
                -0.22989984,
                -0.23044859,
                -0.22511189,
                -0.24077624,
                -0.21348594,
                -0.24692103,
                -0.22384334,
                -0.22933231,
                -0.24660856,
            ],
        ),
    ] {
        let graph = import(t)?;
        let out = tempdir()?;
        let mut engine = package(out.path(), graph.component.into_video_decoder()?)?;
        let req =
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input(
                    "latent",
                    Tensor::from_slice_f32(&data(4 * t), &[1, 2, t as i64, 1, 2])?,
                );
        let output = engine.run_pipeline_outputs(req)?;
        let video = output.aggregate("video").unwrap();
        assert_eq!(video.shape(), &[1, 3, reference.len() as i64, 2, 4]);
        let y = video.to_vec_f32()?;
        for (f, &expected) in reference.iter().enumerate() {
            let actual = y[f * 8 + 1];
            assert!(
                (actual - expected).abs() < 2e-5,
                "{t} frames, output {f}: {actual} vs {expected}"
            );
        }
    }
    assert!(import(0).is_err());
    cfg["temporal_compression_ratio"] = json!(3);
    write(&dir, "config.json", cfg);
    assert!(
        import(5)
            .err()
            .unwrap()
            .to_string()
            .contains("temporal compression")
    );
    Ok(())
}

fn video_fixture(text: usize) -> Result<TempDir> {
    let tmp = tempdir()?;
    let root = tmp.path();
    fixture(&root.join("vae"));
    write(
        root,
        "model_index.json",
        json!({"_class_name":"CogVideoXPipeline","vae":["diffusers","AutoencoderKLCogVideoX"],"transformer":["diffusers","CogVideoXTransformer3DModel"],"scheduler":["diffusers","CogVideoXDDIMScheduler"],"text_encoder":["transformers","T5EncoderModel"],"tokenizer":["transformers","T5Tokenizer"]}),
    );
    write(
        &root.join("scheduler"),
        "scheduler_config.json",
        json!({"_class_name":"CogVideoXDDIMScheduler","beta_end":0.012,"beta_schedule":"scaled_linear","beta_start":0.00085,"clip_sample":false,"num_train_timesteps":1000,"prediction_type":"v_prediction","rescale_betas_zero_snr":true,"set_alpha_to_one":true,"snr_shift_scale":3.0,"steps_offset":0,"timestep_spacing":"trailing"}),
    );
    let dir = root.join("transformer");
    write(
        &dir,
        "config.json",
        json!({"_class_name":"CogVideoXTransformer3DModel","in_channels":2,"out_channels":2,"num_attention_heads":2,"attention_head_dim":16,"time_embed_dim":12,"text_embed_dim":text,"num_layers":2,"sample_width":6,"sample_height":4,"patch_size":2,"flip_sin_to_cos":true,"freq_shift":0,"activation_fn":"gelu-approximate","timestep_activation_fn":"silu","norm_elementwise_affine":true,"norm_eps":1e-5,"attention_bias":true,"sample_frames":5,"temporal_compression_ratio":2,"max_text_seq_length":3,"spatial_interpolation_scale":1.875,"temporal_interpolation_scale":1.0,"use_rotary_positional_embeddings":false,"use_learned_positional_embeddings":false}),
    );
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |t| joint::weights(t, false, false, 2, text),
    );
    Ok(tmp)
}

use nxrt_engine::application::{ApplicationModel, Argument, Tensor as Native, TensorEntry};
use nxrt_metadata::program::Names;

pub(super) struct Clip {
    direct: ApplicationModel,
    archived: ApplicationModel,
    entry: String,
    calls: Names<usize>,
}
impl Clip {
    pub(super) fn open(
        root: &std::path::Path,
        product: nxrt_model_io::program::Product,
        entry: &str,
    ) -> Result<Self> {
        check_components(&product);
        let path = root.join("clip.nxrtpackage");
        nxrt_model_io::program::write(
            &product,
            &path,
            ModelFormat::Binary,
            WeightExport::External,
        )?;
        let direct = ApplicationModel::from_product(
            &product,
            Default::default(),
            Some(TensorEntry::Program(entry.into())),
        )?;
        let archived = ApplicationModel::open_tensors(
            &path,
            Default::default(),
            TensorEntry::Projection(entry.into()),
        )?;
        let calls = product
            .metadata()
            .unwrap()
            .components()
            .iter()
            .map(|(key, _)| (key.clone(), 0))
            .collect();
        Ok(Self {
            direct,
            archived,
            entry: entry.into(),
            calls,
        })
    }
    fn prompt(&self, text: &str, negative: Option<&str>) -> Result<Names<Native>> {
        self.archived
            .prompts(&format!("{}_prompts", self.entry))?
            .encode(text, negative)?
            .into_iter()
            .map(|(name, arg)| {
                let Argument::Tensor(t) = arg else {
                    panic!("expected token tensor")
                };
                Ok((name, t))
            })
            .collect()
    }
    pub(super) fn render(&mut self, args: Names<Native>, shape: [usize; 4]) -> Result<Vec<f32>> {
        let budget = || nxrt_engine::pipeline::program::Budget {
            instructions: 1024,
            events: 0,
            bytes: 32 << 20,
        };
        let result = self.archived.call(
            &TensorEntry::Projection(self.entry.clone()),
            args.clone(),
            budget(),
            &|| false,
        )?;
        let direct = self.direct.call(
            &TensorEntry::Program(self.entry.clone()),
            args,
            budget(),
            &|| false,
        )?;
        assert_eq!(result.invocations, direct.invocations);
        assert_eq!(self.calls.len(), result.invocations.len());
        for (n, count) in self.calls.values_mut().zip(result.invocations) {
            *n = count;
        }
        let video = &result.values["rgb_tchw_01"];
        assert_eq!(video.shape, shape);
        let data = video.to_vec_f32();
        assert_eq!(data, direct.values["video"].to_vec_f32());
        assert!(data.iter().all(|x| (0.0..=1.0).contains(x)));
        Ok(data)
    }
    pub(super) fn component_invocations(&self) -> &Names<usize> {
        &self.calls
    }
}
fn conditioned(n: usize, dims: &[usize], steps: i64) -> Result<Names<Native>> {
    Ok([
        (
            "noise".into(),
            Native::from_f32(dims, &distinct_weights("noise", n))?,
        ),
        (
            "encoder_hidden_states".into(),
            Native::from_f32(&[2, 3, 10], &distinct_weights("text", 60))?,
        ),
        ("steps".into(), Native::from_i64(&[], &[steps])?),
    ]
    .into())
}

#[test]
fn video_caption_sampling_and_decode_share_one_request() -> Result<()> {
    let tmp = video_fixture(10)?;
    let root = tmp.path();
    let import = |pixels| {
        let mut o = media_options(NoiseInput::Supplied, 1, 4);
        o.latent_height = Some(2);
        o.latent_width = Some(4);
        o.max_output_pixels = pixels;
        o.guidance_scale = Some(3.);
        import_conditioned_video(root, 3, Arc::new(Admission), o)
    };
    assert!(import(159).is_err());
    let mut engine = Clip::open(root, import(160)?, "supplied")?;
    let data = engine.render(conditioned(48, &[1, 3, 2, 2, 4], 2)?, [5, 3, 4, 8])?;
    // Diffusers 0.44.0 FP32, two trailing DDIM steps with CFG 3.
    // Pixel (0, 1) from all three channels across the causal boundary.
    for (c, reference) in [
        [0.4132533, 0.41294825, 0.41416577, 0.41099012, 0.41269746],
        [0.3345422, 0.33505875, 0.33515322, 0.33139795, 0.33927506],
        [0.3727532, 0.37367186, 0.374175, 0.3696654, 0.37636358],
    ]
    .into_iter()
    .enumerate()
    {
        for (t, expected) in reference.into_iter().enumerate() {
            let actual = data[(t * 3 + c) * 32 + 1];
            assert!(
                (actual - expected).abs() < 2e-5,
                "frame {t} channel {c}: {actual} vs {expected}"
            );
        }
    }
    let calls = engine.component_invocations();
    for key in ["transformer", "guidance", "solver"] {
        assert_eq!(calls[key], 2);
    }
    for key in ["sampling_grid", "vae", "unscale"] {
        assert_eq!(calls[key], 1);
    }
    Ok(())
}

fn prompt_fixture() -> Result<TempDir> {
    let tmp = video_fixture(32)?;
    let root = tmp.path();
    let flow = flow_text_snapshot()?;
    for folder in ["tokenizer", "text_encoder"] {
        fs::rename(flow.path().join(format!("{folder}_2")), root.join(folder))?;
    }
    Ok(tmp)
}

#[test]
fn video_caption_prompt_runs_once_before_guided_sampling() -> Result<()> {
    let tmp = prompt_fixture()?;
    let root = tmp.path();
    let mut o = media_options(NoiseInput::Supplied, 1, 2);
    o.latent_height = Some(2);
    o.latent_width = Some(4);
    o.max_output_pixels = 160;
    o.guidance_scale = Some(3.);
    let DiffusersExport::Program(model) = crate::import_diffusers(root, Arc::new(Admission), o)?
    else {
        panic!("expected video program")
    };
    let mut engine = Clip::open(root, *model, "supplied")?;
    let run = |engine: &mut Clip, text: &str, negative: &str| -> Result<_> {
        let mut args = engine.prompt(text, Some(negative))?;
        args.insert(
            "noise".into(),
            Native::from_f32(&[1, 3, 2, 2, 4], &distinct_weights("noise", 48))?,
        );
        let data = engine.render(args, [5, 3, 4, 8])?;
        let calls = engine.component_invocations();
        for key in ["t5", "vae"] {
            assert_eq!(calls[key], 1);
        }
        for key in ["transformer", "guidance"] {
            assert_eq!(calls[key], 2);
        }
        Ok(data)
    };
    let a = run(&mut engine, "a", "b")?;
    // Transformers T5EncoderModel without a padding mask on [[4,1,0],[3,1,0]],
    // followed by Diffusers 0.44.0. Check blue at (0,1) across all frames.
    for (t, expected) in [0.3728179, 0.3737341, 0.3742314, 0.36973387, 0.37640134]
        .into_iter()
        .enumerate()
    {
        let actual = a[t * 96 + 65];
        assert!(
            (actual - expected).abs() < 3e-6,
            "frame {t}: {actual} vs {expected}"
        );
    }
    let b = run(&mut engine, "b", "a")?;
    assert!(a.iter().zip(b).any(|(a, b)| (a - b).abs() > 1e-5));
    Ok(())
}

#[test]
fn video_caption_seed_uses_checkpoint_grid_and_explicit_clip_length() -> Result<()> {
    let tmp = prompt_fixture()?;
    let root = tmp.path();
    let import = |frames| {
        let mut o = media_options(NoiseInput::Supplied, 1, 2);
        o.latent_height = None;
        o.latent_width = None;
        o.max_output_pixels = 96;
        import_text_video(root, frames, Arc::new(Admission), o)
    };
    assert!(import(2).is_err());
    let mut engine = Clip::open(root, import(1)?, "seeded")?;
    assert!(engine.prompt("ab", Some("b")).is_err());
    let mut render = |seed: u64| -> Result<_> {
        let mut args = engine.prompt("ab", None)?;
        args.insert(
            "seed".into(),
            Native::from_raw(nxrt_ir::DataType::Uint64, vec![], &seed.to_le_bytes())?,
        );
        let data = engine.render(args, [1, 3, 8, 12])?;
        let calls = engine.component_invocations();
        assert_eq!(calls["draw_noise"], 1);
        assert_eq!(calls["t5"], 1);
        assert!(!calls.contains_key("guidance"));
        Ok(data)
    };
    let first = render(42)?;
    assert_ne!(first, render(43)?);
    assert_eq!(first, render(42)?);
    Ok(())
}

fn wan_weights(t: &mut TensorWriter<'_>, last: usize) {
    filter(t, "post_quant_conv", 2, 2, 1);
    filter(t, "decoder.conv_in", 2, 8, 3);
    let a = "decoder.mid_block.attentions.0";
    t(&format!("{a}.norm.gamma"), &[8, 1, 1]);
    for (name, out) in [("to_qkv", 24), ("proj", 8)] {
        t(&format!("{a}.{name}.weight"), &[out, 8, 1, 1]);
        t(&format!("{a}.{name}.bias"), &[out]);
    }
    for (prefix, i, o) in [
        ("mid_block", 8, 8),
        ("up_blocks.0", 8, 8),
        ("up_blocks.1", 4, 8),
        ("up_blocks.2", 4, 4),
    ] {
        for j in 0..2 {
            let n = format!("decoder.{prefix}.resnets.{j}");
            let input = if j == 0 { i } else { o };
            if input != o {
                filter(t, &format!("{n}.conv_shortcut"), input, o, 1);
            }
            for (l, c) in [(1, input), (2, o)] {
                t(&format!("{n}.norm{l}.gamma"), &[c, 1, 1, 1]);
                filter(t, &format!("{n}.conv{l}"), c, o, 3);
            }
        }
    }
    for i in 0..2 {
        let n = format!("decoder.up_blocks.{i}.upsamplers.0");
        t(&format!("{n}.time_conv.weight"), &[16, 8, 3, 1, 1]);
        t(
            &format!("{n}.time_conv.bias"),
            &[if i == 0 { 16 } else { last }],
        );
        t(&format!("{n}.resample.1.weight"), &[4, 8, 3, 3]);
        t(&format!("{n}.resample.1.bias"), &[4]);
    }
    t("decoder.norm_out.gamma", &[4, 1, 1, 1]);
    filter(t, "decoder.conv_out", 4, 3, 3);
}

#[test]
fn wan_causal_decoder_matches_bypassed_first_frame_and_learned_phases() -> Result<()> {
    let tmp = tempdir()?;
    let dir = tmp.path().join("vae");
    write(
        &dir,
        "config.json",
        json!({"_class_name":"AutoencoderKLWan","base_dim":4,"z_dim":2,"dim_mult":[1,2,2],"num_res_blocks":1,"temperal_downsample":[true,true],"attn_scales":[],"dropout":0.0,"latents_mean":[0.,0.],"latents_std":[1.,1.]}),
    );
    let save = |last| save_wan(&dir, last);
    save(16);
    let import = |t| {
        import_wan_decoder(
            &dir,
            [t, 2, 3],
            Limits::default(),
            WeightLimits::default(),
            nxrt_mobius::builder::Limits {
                max_nodes: 10000,
                max_inline_bytes: 1000000,
            },
            Arc::new(Admission),
        )
    };
    // Diffusers 0.44.0 AutoencoderKLWan.decode in FP32, pixel (3,4).
    for (t, expected) in [
        (1, &[-0.3031275f32][..]),
        (
            2,
            &[-0.3031243, -0.30560613, -0.2619203, -0.3260537, -0.2958491][..],
        ),
        (
            3,
            &[
                -0.30312747,
                -0.3056031,
                -0.26192737,
                -0.326053,
                -0.29585016,
                -0.3180656,
                -0.2967241,
                -0.3142668,
                -0.30282378,
            ][..],
        ),
    ] {
        check_clip(import(t)?, t, expected)?;
    }
    save(15);
    assert!(
        import(1)
            .err()
            .unwrap()
            .to_string()
            .contains("time_conv.bias")
    );
    Ok(())
}

fn save_wan(dir: &std::path::Path, last: usize) {
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        |k, n| {
            let mut a = distinct_weights(k, n);
            for v in &mut a {
                if k.ends_with(".gamma") {
                    *v += 1.;
                }
                if k.ends_with(".weight") {
                    *v *= 0.25;
                }
            }
            a
        },
        |t| wan_weights(t, last),
    )
}
fn wan_fixture(text: usize) -> TempDir {
    let tmp = super::video::with_output(
        VideoDenoiser::Wan { extent: [2, 2, 4] },
        1,
        false,
        None,
        2,
        text,
    );
    let root = tmp.path();
    write(
        root,
        "model_index.json",
        json!({"_class_name":"WanPipeline","vae":["diffusers","AutoencoderKLWan"],"transformer":["diffusers","WanTransformer3DModel"],"scheduler":["diffusers","UniPCMultistepScheduler"],"text_encoder":["transformers","UMT5EncoderModel"],"tokenizer":["transformers","T5TokenizerFast"]}),
    );
    let dir = root.join("vae");
    write(
        &dir,
        "config.json",
        json!({"_class_name":"AutoencoderKLWan","base_dim":4,"z_dim":2,"dim_mult":[1,2,2],"num_res_blocks":1,"temperal_downsample":[true,true],"attn_scales":[],"dropout":0.0,"latents_mean":[0.2,-0.1],"latents_std":[1.5,0.7]}),
    );
    save_wan(&dir, 16);
    wan_scheduler(root, 2);
    tmp
}
fn wan_scheduler(root: &std::path::Path, order: usize) {
    write(
        root,
        "scheduler/scheduler_config.json",
        json!({"_class_name":"UniPCMultistepScheduler","num_train_timesteps":1000,"flow_shift":3.0,"use_flow_sigmas":true,"prediction_type":"flow_prediction","solver_type":"bh2","solver_order":order,"predict_x0":true,"lower_order_final":true,"final_sigmas_type":"zero"}),
    )
}

#[test]
fn wan_sampling_replays_with_request_local_history() -> Result<()> {
    let tmp = wan_fixture(10);
    let root = tmp.path();
    let import = |budget| {
        let mut o = media_options(NoiseInput::Supplied, 1, 4);
        o.t5_tokens = std::num::NonZeroUsize::new(3);
        o.latent_height = Some(2);
        o.latent_width = Some(4);
        o.guidance_scale = Some(3.);
        o.max_output_pixels = budget;
        import_conditioned_video(root, 2, Arc::new(Admission), o)
    };
    wan_scheduler(root, 1);
    assert!(import(640).is_err());
    wan_scheduler(root, 2);
    assert!(import(639).is_err());
    let mut engine = Clip::open(root, import(640)?, "supplied")?;
    let render = |engine: &mut Clip, steps: i64| {
        engine.render(conditioned(32, &[1, 2, 2, 2, 4], steps)?, [5, 3, 8, 16])
    };
    let first = render(&mut engine, 3)?;
    // Diffusers 0.44 FP32, CFG 3 and three UniPC steps. Check each frame
    // after unequal per-channel scaling, causal expansion and RGB ordering.
    for (channel, reference) in [
        [0.4151072, 0.38918796, 0.41657493, 0.42940146, 0.43078867],
        [0.34846413, 0.34714362, 0.36906654, 0.33698756, 0.35206628],
        [0.3667938, 0.384974, 0.35082185, 0.36681372, 0.34831583],
    ]
    .into_iter()
    .enumerate()
    {
        for (frame, expected) in reference.into_iter().enumerate() {
            let actual = first[(frame * 3 + channel) * 128 + 3 * 16 + 4];
            assert!(
                (actual - expected).abs() < 2e-5,
                "{frame}/{channel}: {actual} vs {expected}"
            );
        }
    }
    let calls = engine.component_invocations();
    for key in ["transformer", "guidance", "solver"] {
        assert_eq!(calls[key], 3);
    }
    for key in ["sampling_grid", "vae", "unscale"] {
        assert_eq!(calls[key], 1);
    }
    assert_ne!(first, render(&mut engine, 1)?);
    assert_eq!(first, render(&mut engine, 3)?);
    Ok(())
}

fn wan_prompt_fixture() -> Result<TempDir> {
    let tmp = wan_fixture(32);
    let root = tmp.path();
    let flow = flow_text_snapshot()?;
    for folder in ["tokenizer", "text_encoder"] {
        fs::rename(flow.path().join(format!("{folder}_2")), root.join(folder))?;
    }
    let file = "text_encoder/config.json";
    let mut cfg: serde_json::Value = read_json(&root.join(file), Limits::default())?;
    let tokenizer = "tokenizer/tokenizer_config.json";
    let mut config: serde_json::Value = read_json(&root.join(tokenizer), Limits::default())?;
    config["model_max_length"] = serde_json::from_str("1000000000000000019884624838656")?;
    write(root, tokenizer, config);
    cfg["scalable_attention"] = json!(true);
    cfg["model_type"] = json!("umt5");
    cfg["architectures"] = json!(["UMT5EncoderModel"]);
    cfg["feed_forward_proj"] = json!("relu");
    write(root, file, cfg);
    Ok(tmp)
}
#[test]
fn wan_prompt_encodes_once_and_masks_padding_before_sampling() -> Result<()> {
    let tmp = wan_prompt_fixture()?;
    let root = tmp.path();
    let mut o = media_options(NoiseInput::Supplied, 1, 2);
    o.t5_tokens = std::num::NonZeroUsize::new(3);
    o.latent_height = Some(2);
    o.latent_width = Some(4);
    o.max_output_pixels = 640;
    o.guidance_scale = Some(3.);
    let mut engine = Clip::open(
        root,
        import_text_video(root, 2, Arc::new(Admission), o)?,
        "supplied",
    )?;
    let mut run = |text: &str| -> Result<_> {
        let mut args = engine.prompt(text, Some("b"))?;
        args.insert(
            "noise".into(),
            Native::from_f32(&[1, 2, 2, 2, 4], &distinct_weights("noise", 32))?,
        );
        let data = engine.render(args, [5, 3, 8, 16])?;
        let calls = engine.component_invocations();
        for key in ["padding", "t5", "mask_caption", "vae"] {
            assert_eq!(calls[key], 1);
        }
        assert_eq!(calls["transformer"], 2);
        Ok(data)
    };
    let first = run("a")?;
    // Transformers UMT5 on [[4,1,0],[3,1,0]] with masked keys and zeroed
    // padding followed by Diffusers Wan, CFG 3 and two UniPC steps.
    for (frame, expected) in [0.34846115, 0.34714705, 0.36906302, 0.3369856, 0.3520676]
        .into_iter()
        .enumerate()
    {
        let actual = first[(frame * 3 + 1) * 128 + 3 * 16 + 4];
        assert!(
            (actual - expected).abs() < 2e-5,
            "{frame}: {actual} vs {expected}"
        );
    }
    assert_ne!(first, run("b")?);
    assert_eq!(first, run("a")?);
    Ok(())
}

fn check_clip(component: ComponentGraph, t: usize, expected: &[f32]) -> Result<()> {
    let output = tempdir()?;
    let mut engine = package(output.path(), component.into_video_decoder()?)?;
    let req = PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
        .with_input(
            "latent",
            Tensor::from_slice_f32(&data(12 * t), &[1, 2, t as i64, 2, 3])?,
        );
    let result = engine.run_pipeline_outputs(req)?;
    let y = result.aggregate("video").unwrap();
    assert_eq!(y.shape(), &[1, 3, expected.len() as i64, 8, 12]);
    let pixels = y.to_vec_f32()?;
    for (i, v) in expected.iter().enumerate() {
        let actual = pixels[(expected.len() + i) * 96 + 40];
        assert!(
            (actual - v).abs() < 2e-5,
            "frame {i} of {t} latents: {actual} vs {v}"
        );
    }

    Ok(())
}

fn grouped_weights(t: &mut TensorWriter<'_>) {
    fn norm(t: &mut TensorWriter<'_>, n: &str, c: usize) {
        for p in ["weight", "bias"] {
            t(&format!("{n}.{p}"), &[c]);
        }
    }
    filter(t, "post_quant_conv", 2, 2, 1);
    filter(t, "decoder.conv_in.conv", 2, 4, 3);
    let attention = "decoder.mid_block.attentions.0";
    norm(t, &format!("{attention}.group_norm"), 4);
    for p in ["to_q", "to_k", "to_v", "to_out.0"] {
        t(&format!("{attention}.{p}.weight"), &[4, 4]);
        t(&format!("{attention}.{p}.bias"), &[4]);
    }
    let mut input = 4;
    for (stage, out) in [
        ("mid_block", 4),
        ("up_blocks.0", 4),
        ("up_blocks.1", 4),
        ("up_blocks.2", 2),
    ] {
        for j in 0..2 {
            let n = format!("decoder.{stage}.resnets.{j}");
            norm(t, &format!("{n}.norm1"), input);
            norm(t, &format!("{n}.norm2"), out);
            filter(t, &format!("{n}.conv1.conv"), input, out, 3);
            filter(t, &format!("{n}.conv2.conv"), out, out, 3);
            if input != out {
                filter(t, &format!("{n}.conv_shortcut.conv"), input, out, 1);
            }
            input = out;
        }
        if matches!(stage, "up_blocks.0" | "up_blocks.1") {
            filter(
                t,
                &format!("decoder.{stage}.upsamplers.0.conv.conv"),
                out,
                out,
                3,
            );
        }
    }
    norm(t, "decoder.conv_norm_out", 2);
    filter(t, "decoder.conv_out.conv", 2, 3, 3);
}
pub(super) fn grouped_fixture(dir: &std::path::Path) -> serde_json::Value {
    let cfg = json!({"_class_name":"AutoencoderKLHunyuanVideo","act_fn":"silu","block_out_channels":[2,4,4],
 "down_block_types":vec!["HunyuanVideoDownBlock3D";3],"up_block_types":vec!["HunyuanVideoUpBlock3D";3],
 "in_channels":3,"out_channels":3,"latent_channels":2,"layers_per_block":1,"norm_num_groups":1,
 "scaling_factor":0.476986,"temporal_compression_ratio":4,"spatial_compression_ratio":4,"mid_block_add_attention":true});
    write(dir, "config.json", cfg.clone());
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        "F32",
        |k, n| {
            let mut a = distinct_weights(k, n);
            if k.ends_with(".weight") {
                // Vary filters independently so repeated coefficients do not
                // collapse the group variance at replicated boundaries.
                let offset = k.bytes().map(usize::from).sum::<usize>();
                for (j, v) in a.iter_mut().enumerate() {
                    if k.contains("norm") {
                        *v += 1.;
                    } else if !k.contains("attentions") {
                        let i = (offset + j) % 101;
                        *v = (((i * i * 17 + i * 11) % 101) as f32 - 50.) / 512.;
                    }
                }
            }
            a
        },
        grouped_weights,
    );
    cfg
}
#[test]
fn hunyuan_video_decoder_matches_frame_prefix_attention_and_replicated_edges() -> Result<()> {
    let tmp = tempdir()?;
    let dir = tmp.path().join("vae");
    let mut cfg = grouped_fixture(&dir);
    let import = |t| {
        import_hunyuan_video_decoder(
            &dir,
            [t, 2, 3],
            Limits::default(),
            WeightLimits::default(),
            nxrt_mobius::builder::Limits {
                max_nodes: 2048,
                max_inline_bytes: 65536,
            },
            Arc::new(Admission),
        )
    };
    // Diffusers 0.44.0 FP32, green channel at (3,4) for every decoded frame.
    for (t, expected) in [
        (1, &[-0.3222491][..]),
        (
            2,
            &[-0.2757782, -0.275859, -0.2761056, -0.2765604, -0.2771][..],
        ),
        (
            3,
            &[
                -0.32151, -0.3215086, -0.3215132, -0.3215363, -0.3215543, -0.3215327, -0.3215697,
                -0.3215064, -0.3214527,
            ][..],
        ),
        (
            5,
            &[
                -0.2508488, -0.2508039, -0.2504256, -0.2499756, -0.2501006, -0.2515363, -0.2512039,
                -0.253552, -0.2583134, -0.2602925, -0.2613217, -0.2638741, -0.2709642, -0.2735901,
                -0.2880434, -0.3012431, -0.3129982,
            ][..],
        ),
        (
            7,
            &[
                -0.3176231, -0.3176144, -0.3176158, -0.31761, -0.317542, -0.3177402, -0.3175854,
                -0.3176223, -0.3174888, -0.3172684, -0.317867, -0.3178575, -0.3186084, -0.3175625,
                -0.3187607, -0.3188142, -0.3204234, -0.3220402, -0.3218152, -0.3220355, -0.3220128,
                -0.3220413, -0.3225106, -0.3218811, -0.3235451,
            ][..],
        ),
        (
            8,
            &[
                -0.3225288, -0.3225202, -0.3224989, -0.3223992, -0.3222727, -0.3222904, -0.3220071,
                -0.3223724, -0.322364, -0.3225873, -0.3225473, -0.3223211, -0.3215765, -0.3216367,
                -0.3063794, -0.2912121, -0.2763543, -0.2616999, -0.2609027, -0.2590206, -0.259686,
                -0.2620609, -0.2541272, -0.253156, -0.2542748, -0.2517711, -0.2637798, -0.2875042,
                -0.3066744,
            ][..],
        ),
    ] {
        let graph = import(t)?;
        assert_eq!(graph.spatial_factor, 4);
        assert_eq!(graph.scaling_factor, 0.476986);
        check_clip(graph.component, t, expected)?;
    }
    assert!(import(0).is_err());
    assert!(import(usize::MAX).is_err());
    cfg["temporal_compression_ratio"] = json!(2);
    write(&dir, "config.json", cfg);
    assert!(import(2).is_err());
    Ok(())
}

#[test]
fn video_programs_survive_relocation() -> Result<()> {
    const REOPEN: &str = "NXRT_TEST_VIDEO_REOPEN";
    const PROFILES: [&str; 3] = ["cog", "wan", "distilled"];
    const ENTRIES: [&str; 2] = ["seeded", "supplied"];
    fn evaluate(
        mut model: ApplicationModel,
        profile: &str,
        entry: &str,
        key: &str,
    ) -> Result<Vec<u8>> {
        let mut args = if profile == "distilled" {
            [
                (
                    "encoder_hidden_states".into(),
                    Argument::Tensor(Native::from_f32(&[1, 3, 10], &values(30))?),
                ),
                (
                    "pooled_projections".into(),
                    Argument::Tensor(Native::from_f32(&[1, 8], &values(8))?),
                ),
            ]
            .into()
        } else {
            model
                .prompts(&format!("{entry}_prompts"))?
                .encode("a", Some("b"))?
        };
        if entry == "seeded" {
            args.insert(
                "seed".into(),
                Argument::Tensor(Native::from_raw(
                    nxrt_ir::DataType::Uint64,
                    vec![],
                    &42u64.to_le_bytes(),
                )?),
            );
        } else {
            let shape = match profile {
                "cog" => [1, 3, 2, 2, 4],
                "wan" => [1, 2, 2, 2, 4],
                _ => [1, 2, 2, 4, 4],
            };
            args.insert(
                "noise".into(),
                Argument::Tensor(Native::from_f32(&shape, &values(shape.iter().product()))?),
            );
        }
        Ok(model.run(args)?[key]
            .to_vec_f32()
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect())
    }
    if let Some(dir) = std::env::var_os(REOPEN) {
        let dir = std::path::Path::new(&dir);
        for profile in PROFILES {
            for entry in ENTRIES {
                let app = ApplicationModel::open_tensors(
                    &dir.join(format!("{profile}.nxrtpackage")),
                    Default::default(),
                    TensorEntry::Projection(entry.into()),
                )?;
                let actual = evaluate(app, profile, entry, "rgb_tchw_01")?;
                let expected = fs::read(dir.join(format!("{profile}.{entry}.rgb")))?;
                assert!(
                    actual == expected,
                    "different {profile} {entry} pixels after relocation"
                );
            }
        }
        println!("verified relocated video programs");
        return Ok(());
    }
    let dir = tempdir()?;
    for profile in PROFILES {
        let (source, frames, height) = match profile {
            "cog" => (prompt_fixture()?, 3, 2),
            "wan" => (wan_prompt_fixture()?, 2, 2),
            _ => (super::joint_video::distilled_fixture()?, 2, 4),
        };
        let root = source.path();
        let mut o = media_options(NoiseInput::Supplied, 1, 2);
        o.latent_height = Some(height);
        o.latent_width = Some(4);
        o.max_output_pixels = 1280;
        if profile != "cog" {
            o.t5_tokens = std::num::NonZeroUsize::new(3);
        }
        let product = if profile == "distilled" {
            import_conditioned_video(root, frames, Arc::new(Admission), o)?
        } else {
            o.guidance_scale = Some(3.);
            import_text_video(root, frames, Arc::new(Admission), o)?
        };
        check_components(&product);
        let archive = root.join("clip.nxrtpackage");
        nxrt_model_io::program::write(
            &product,
            &archive,
            ModelFormat::Binary,
            WeightExport::External,
        )?;
        fs::rename(archive, dir.path().join(format!("{profile}.nxrtpackage")))?;
        for entry in ENTRIES {
            let app = ApplicationModel::from_product(
                &product,
                Default::default(),
                Some(TensorEntry::Program(entry.into())),
            )?;
            let bytes = evaluate(app, profile, entry, "video")?;
            fs::write(dir.path().join(format!("{profile}.{entry}.rgb")), bytes)?;
        }
    }
    let child = std::process::Command::new(std::env::current_exe()?)
        .args(["video_programs_survive_relocation", "--nocapture"])
        .env(REOPEN, dir.path())
        .output()?;
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(
        child.status.success() && stdout.contains("verified relocated video programs"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
    Ok(())
}
