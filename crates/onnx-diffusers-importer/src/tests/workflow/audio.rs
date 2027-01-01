use super::*;

fn snapshot() -> TempDir {
    with_global(6)
}
fn with_global(global: usize) -> TempDir {
    let root = tempdir().unwrap();
    write(
        root.path(),
        "transformer/config.json",
        json!({"_class_name":"StableAudioDiTModel","sample_size":8,"in_channels":4,"out_channels":4,"num_layers":2,"attention_head_dim":8,"num_attention_heads":2,"num_key_value_attention_heads":1,"cross_attention_dim":12,"time_proj_dim":8,"global_states_input_dim":global,"cross_attention_input_dim":10}),
    );
    named_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        "F32",
        weight_values,
        |tensor| {
            let mut pair = |n: &str, s: &[usize], bias: bool| {
                tensor(&format!("{n}.weight"), s);
                if bias {
                    tensor(&format!("{n}.bias"), &s[..1]);
                }
            };
            pair("time_proj", &[4], false);
            for (name, input, d, bias) in [
                ("timestep_proj", 8, 16, true),
                ("global_proj", global, 16, false),
                ("cross_attention_proj", 10, 12, false),
            ] {
                pair(&format!("{name}.0"), &[d, input], bias);
                pair(&format!("{name}.2"), &[d, d], bias);
            }
            for n in ["preprocess_conv", "postprocess_conv"] {
                pair(n, &[4, 4, 1], false);
            }
            pair("proj_in", &[16, 4], false);
            pair("proj_out", &[4, 16], false);
            for i in 0..2 {
                let n = format!("transformer_blocks.{i}");
                for j in 1..=3 {
                    pair(&format!("{n}.norm{j}"), &[16], true);
                }
                for (j, kv, src) in [(1, 16, 16), (2, 8, 12)] {
                    for axis in ["to_q", "to_out.0"] {
                        pair(&format!("{n}.attn{j}.{axis}"), &[16, 16], false);
                    }
                    for axis in ["to_k", "to_v"] {
                        pair(&format!("{n}.attn{j}.{axis}"), &[kv, src], false);
                    }
                }
                pair(&format!("{n}.ff.net.0.proj"), &[128, 16], true);
                pair(&format!("{n}.ff.net.2"), &[16, 64], true);
            }
        },
    );
    root
}

// Diffusers 0fe91f0 StableAudioDiTModel. Each tensor starts its own
// values sequence, scaled by -0.75 in the second block. Split-half
// rotation covers four of eight channels and includes the duration row.
#[test]
fn stable_audio_reuses_one_package_for_two_lengths() -> Result<()> {
    let mut comparisons = References::default();
    let root = snapshot();
    let dir = root.path().join("transformer");
    let build = || {
        import_stable_audio(
            &dir,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    let mut engine = package(root.path(), build()?.into_transformer()?)?;
    let short: [f32; 40] = [
        0.079376, 0.084062, 0.088663, 0.093016, 0.081172, 0.040423, 0.030921, 0.021656, 0.012796,
        0.005269, -0.029092, -0.034568, -0.040235, -0.045838, 0.021747, -0.074304, -0.064876,
        -0.054989, -0.044496, -0.12653, 0.081418, 0.086206, 0.090938, 0.079409, 0.083339, 0.03606,
        0.026697, 0.017663, 0.009783, 0.000956, -0.050543, -0.056054, -0.061881, 0.004525,
        -0.001445, -0.064658, -0.055021, -0.044786, -0.126973, -0.116013,
    ];
    let full: [f32; 64] = [
        0.063631, 0.068664, 0.0736, 0.10693, 0.11075, 0.114871, 0.11926, 0.123652, 0.013962,
        0.003675, -0.005719, 0.049989, 0.041663, 0.032347, 0.022456, 0.01284, 0.020859, 0.014276,
        0.008234, -0.040194, -0.04581, -0.05189, -0.058117, -0.064075, -0.066752, -0.057218,
        -0.047559, -0.181969, -0.171467, -0.16135, -0.151606, -0.141832, 0.126538, 0.11791,
        0.121739, 0.125359, 0.129016, 0.132895, 0.059643, 0.064319, 0.039111, 0.029899, 0.021191,
        0.012394, 0.003391, -0.005911, 0.023167, 0.013794, -0.09346, -0.027815, -0.03362,
        -0.039453, -0.045261, -0.050865, -0.005272, -0.010779, -0.098162, -0.181445, -0.171376,
        -0.161092, -0.15059, -0.14008, -0.077542, -0.06779,
    ];
    for (frames, expected) in [(5, &short[..]), (8, &full[..]), (5, &short[..])] {
        let req = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![]),
            options: Default::default(),
        })
        .with_input(
            "sample",
            Tensor::from_slice_f32(&values(8 * frames), &[2, 4, frames as i64])?,
        )
        .with_input("timestep", Tensor::from_slice_f32(&[0.43, 0.72], &[2])?)
        .with_input(
            "encoder_hidden_states",
            Tensor::from_slice_f32(&values(60), &[2, 3, 10])?,
        )
        .with_input(
            "global_hidden_states",
            Tensor::from_slice_f32(&values(12), &[2, 1, 6])?,
        );
        let actual = engine
            .run_pipeline_outputs(req)?
            .aggregate("noise_pred")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(actual.len(), expected.len());
        comparisons.compare(&actual, expected, 2e-5, format_args!("length {frames}"));
    }
    let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
    for (key, bad) in [
        ("num_key_value_attention_heads", 3),
        ("time_proj_dim", 7),
        ("global_states_input_dim", 5),
    ] {
        let mut changed = cfg.clone();
        changed[key] = json!(bad);
        write(&dir, "config.json", changed);
        assert!(build().is_err(), "{key}");
    }
    comparisons.finish()
}

fn adaptive_snapshot(diff: bool) -> TempDir {
    let root = tempdir().unwrap();
    write(
        root.path(),
        "transformer/config.json",
        json!({"_class_name":"StableAudio3DiTModel","io_channels":4,"embed_dim":16,"patch_size":1,"depth":2,"num_heads":2,"cond_token_dim":10,"global_cond_dim":6,"local_add_cond_dim":5,"timestep_features_dim":8,"ff_mult":2.5,"num_memory_tokens":2,"use_differential_attention":diff}),
    );
    named_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        "F32",
        weight_values,
        |tensor| {
            tensor("prompt_padding_embedding", &[10]);
            tensor("memory_tokens", &[2, 16]);
            tensor("rotary_pos_emb.inv_freq", &[2]);
            for n in ["preprocess_conv", "postprocess_conv"] {
                tensor(&format!("{n}.weight"), &[4, 4, 1]);
            }
            tensor("proj_in.weight", &[16, 4]);
            tensor("proj_out.weight", &[4, 16]);
            for i in 0..2 {
                let n = format!("transformer_blocks.{i}");
                tensor(&format!("{n}.to_scale_shift_gate"), &[96]);
                for norm in ["pre_norm", "cross_attend_norm", "ff_norm"] {
                    tensor(&format!("{n}.{norm}.gamma"), &[16]);
                }
                for attn in ["self_attn", "cross_attn"] {
                    for qk in ["q", "k"] {
                        tensor(&format!("{n}.{attn}.{qk}_norm.gamma"), &[8]);
                    }
                    tensor(&format!("{n}.{attn}.to_out.weight"), &[16, 16]);
                }
                tensor(
                    &format!("{n}.self_attn.to_qkv.weight"),
                    &[if diff { 80 } else { 48 }, 16],
                );
                tensor(
                    &format!("{n}.cross_attn.to_q.weight"),
                    &[if diff { 32 } else { 16 }, 16],
                );
                tensor(
                    &format!("{n}.cross_attn.to_kv.weight"),
                    &[if diff { 48 } else { 32 }, 16],
                );
            }
            let mut linear = |name: &str, i, o, bias: bool| {
                tensor(&format!("{name}.weight"), &[o, i]);
                if bias {
                    tensor(&format!("{name}.bias"), &[o]);
                }
            };
            for (name, input, out, bias) in [
                ("to_timestep_embed", 8, 16, true),
                ("to_global_embed", 6, 16, false),
                ("to_cond_embed", 10, 16, false),
                ("global_cond_embedder", 16, 96, true),
            ] {
                linear(&format!("{name}.0"), input, 16, bias);
                linear(&format!("{name}.2"), 16, out, bias);
            }
            for i in 0..2 {
                let n = format!("transformer_blocks.{i}");
                linear(&format!("{n}.ff.proj_in"), 16, 80, true);
                linear(&format!("{n}.ff.proj_out"), 40, 16, true);
                linear(&format!("{n}.to_local_embed.0"), 5, 16, true);
                linear(&format!("{n}.to_local_embed.2"), 16, 16, true);
            }
        },
    );
    root
}

// Diffusers 0fe91f0 StableAudio3DiTModel, including a non-default
// rotary frequency buffer filled using the same rule as the parameters.
#[test]
fn stable_audio_three_modes_share_original_weights() -> Result<()> {
    let mut comparisons = References::default();
    let expected: [[[f32; 40]; 2]; 2] = [
        [
            [
                0.059917, 0.064832, 0.069638, 0.074318, 0.049482, -0.037641, -0.045872, -0.05402,
                -0.0621, -0.059451, -0.090306, -0.098413, -0.106448, -0.114335, -0.046053,
                -0.142637, -0.130546, -0.118383, -0.10616, -0.190522, 0.052232, 0.056931, 0.06152,
                0.037442, 0.042463, -0.036517, -0.044655, -0.052734, -0.051152, -0.059406,
                -0.09907, -0.106801, -0.114402, -0.047048, -0.05492, -0.114579, -0.102453,
                -0.090256, -0.174157, -0.162447,
            ],
            [
                0.117182, 0.123011, 0.128914, 0.134888, 0.107288, -0.015256, -0.026513, -0.037739,
                -0.048939, -0.071806, -0.220568, -0.223694, -0.226833, -0.22998, -0.177056,
                -0.127035, -0.120506, -0.114078, -0.107756, -0.179179, 0.110281, 0.116166,
                0.122114, 0.078566, 0.084337, -0.047116, -0.058494, -0.06985, -0.036435, -0.048054,
                -0.219777, -0.222825, -0.225871, -0.176152, -0.179141, -0.12326, -0.116874,
                -0.110579, -0.127618, -0.120804,
            ],
        ],
        [
            [
                0.074304, 0.082074, 0.088524, 0.093941, 0.043156, 0.038734, 0.031209, 0.024619,
                0.018164, 0.06196, -0.058274, -0.073521, -0.087003, -0.098397, -0.014978,
                -0.123186, -0.111081, -0.099236, -0.087418, -0.183029, 0.082459, 0.088889, 0.0943,
                0.043162, 0.050375, 0.030108, 0.023464, 0.016933, 0.061193, 0.056551, -0.073166,
                -0.086488, -0.097773, -0.014687, -0.029252, -0.109852, -0.098239, -0.086606,
                -0.181585, -0.170224,
            ],
            [
                0.111422, 0.118044, 0.124806, 0.131671, 0.099371, 0.079825, 0.068183, 0.056551,
                0.044942, 0.025596, -0.191937, -0.195333, -0.198805, -0.202338, -0.150121,
                -0.094691, -0.088449, -0.082378, -0.076468, -0.143045, 0.11682, 0.123643, 0.130582,
                0.083976, 0.090312, 0.03709, 0.025151, 0.013233, 0.050952, 0.038597, -0.190704,
                -0.194085, -0.197546, -0.149594, -0.152543, -0.103894, -0.09799, -0.092262,
                -0.106818, -0.10012,
            ],
        ],
    ];
    for (diff, refs) in [false, true].into_iter().zip(expected) {
        let root = adaptive_snapshot(diff);
        let dir = root.path().join("transformer");
        for (mode, reference) in [StableAudio3::Generate, StableAudio3::Inpaint]
            .into_iter()
            .zip(refs)
        {
            let graph = mode.import(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )?;
            let local = mode == StableAudio3::Inpaint;
            let local_parameters = graph
                .graph
                .initializers()
                .keys()
                .filter(|id| {
                    graph
                        .graph
                        .value(**id)
                        .name
                        .as_deref()
                        .is_some_and(|n| n.contains(".to_local_embed."))
                })
                .count();
            assert_eq!(local_parameters, if local { 8 } else { 0 });
            let mut engine = package(root.path(), graph.into_transformer()?)?;
            let mut req = PipelineGenerateRequest::new(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(vec![]),
                options: Default::default(),
            })
            .with_input("sample", Tensor::from_slice_f32(&values(40), &[2, 4, 5])?)
            .with_input("timestep", Tensor::from_slice_f32(&[0.43, 0.72], &[2])?)
            .with_input(
                "encoder_hidden_states",
                Tensor::from_slice_f32(&values(60), &[2, 3, 10])?,
            )
            .with_input(
                "encoder_attention_mask",
                Tensor::from_slice_f32(&[1., 1., 0., 1., 0., 1.], &[2, 3])?,
            )
            .with_input(
                "global_hidden_states",
                Tensor::from_slice_f32(&values(12), &[2, 6])?,
            );

            if local {
                req = req.with_input(
                    "local_add_cond",
                    Tensor::from_slice_f32(&values(50), &[2, 5, 5])?,
                );
            }
            let actual = engine
                .run_pipeline_outputs(req)?
                .aggregate("noise_pred")
                .unwrap()
                .to_vec_f32()?;
            assert_eq!(actual.len(), reference.len());
            comparisons.compare(
                &actual,
                &reference,
                2e-5,
                format_args!("diff={diff} local={local}"),
            );
            drop(engine);
            if !local {
                fs::rename(root.path().join("bundle"), root.path().join("generation"))?;
            }
        }
    }
    comparisons.finish()
}

#[test]
fn adaptive_audio_rejects_inconsistent_projections() -> Result<()> {
    let root = adaptive_snapshot(true);
    let dir = root.path().join("transformer");
    let config: Value = read_json(&dir.join("config.json"), Limits::default())?;
    for (name, value) in [
        ("num_heads", json!(3)),
        ("use_differential_attention", json!(false)),
        ("local_add_cond_dim", json!(3)),
        ("patch_size", json!(2)),
        ("num_memory_tokens", json!(0)),
    ] {
        let mut bad = config.clone();
        bad[name] = value;
        write(&dir, "config.json", bad);
        for mode in [StableAudio3::Generate, StableAudio3::Inpaint] {
            assert!(
                mode.import(
                    &dir,
                    Limits::default(),
                    WeightLimits::default(),
                    dance::limits(),
                    Arc::new(Admission)
                )
                .is_err(),
                "{name}"
            );
        }
    }
    Ok(())
}
mod ace;
mod longcat;

fn oobleck(dir: &Path, dtype: &str, modern: bool, channels: usize) -> serde_json::Value {
    let cfg = json!({"_class_name":"AutoencoderOobleck","decoder_channels":4,"channel_multiples":[1,2],"downsampling_ratios":[2,3],"decoder_input_channels":channels,"encoder_hidden_size":4,"audio_channels":2,"sampling_rate":16000});
    write(dir, "config.json", cfg.clone());
    named_weights(
        &dir.join("diffusion_pytorch_model.safetensors"),
        dtype,
        |name, n| {
            let canonical = name
                .replace("parametrizations.weight.original0", "weight_g")
                .replace("parametrizations.weight.original1", "weight_v");
            distinct_weights(&canonical, n)
        },
        |t| {
            t("encoder.conv1.bias", &[4]);
            let mut filter = |n: &str, shape: [usize; 3], bias: Option<usize>| {
                let (g, v) = if modern {
                    (
                        "parametrizations.weight.original0",
                        "parametrizations.weight.original1",
                    )
                } else {
                    ("weight_g", "weight_v")
                };
                t(&format!("{n}.{g}"), &[shape[0], 1, 1]);
                t(&format!("{n}.{v}"), &shape);
                if let Some(d) = bias {
                    t(&format!("{n}.bias"), &[d]);
                }
            };
            filter("decoder.conv1", [8, channels, 7], Some(8));
            for (i, shape) in [[8, 4, 6], [4, 4, 4]].into_iter().enumerate() {
                let n = format!("decoder.block.{i}");
                filter(&format!("{n}.conv_t1"), shape, Some(4));
                for j in 1..=3 {
                    filter(&format!("{n}.res_unit{j}.conv1"), [4, 4, 7], Some(4));
                    filter(&format!("{n}.res_unit{j}.conv2"), [4, 4, 1], Some(4));
                }
            }
            filter("decoder.conv2", [2, 4, 7], None);
            for k in ["alpha", "beta"] {
                t(&format!("decoder.snake1.{k}"), &[1, 4, 1]);
                for (i, d) in [8, 4].into_iter().enumerate() {
                    t(&format!("decoder.block.{i}.snake1.{k}"), &[1, d, 1]);
                    for j in 1..=3 {
                        for s in 1..=2 {
                            t(
                                &format!("decoder.block.{i}.res_unit{j}.snake{s}.{k}"),
                                &[1, 4, 1],
                            );
                        }
                    }
                }
            }
        },
    );
    cfg
}

use nxrt_engine::application::{
    ApplicationModel, Argument, Inputs, Tensor as NativeTensor, TensorEntry,
};

fn noise_input() -> Result<Argument> {
    Ok(Argument::Tensor(NativeTensor::from_f32(
        &[1, 4, 8],
        &values(32),
    )?))
}
fn integer(mut inputs: Inputs, key: &str, n: i64) -> Result<Inputs> {
    inputs.insert(
        key.into(),
        Argument::Tensor(NativeTensor::from_i64(&[], &[n])?),
    );
    Ok(inputs)
}
fn supplied(path: &Path, model: nxrt_model_io::program::Product) -> Result<ApplicationModel> {
    check_components(&model);
    nxrt_model_io::program::write(&model, path, ModelFormat::Binary, WeightExport::External)?;
    ApplicationModel::open_tensors(
        path,
        Default::default(),
        TensorEntry::Program("supplied".into()),
    )
}
#[test]
fn stable_audio_sampling_replays_after_step_overrides() -> Result<()> {
    let root = snapshot();
    oobleck(&root.path().join("vae"), "F16", true, 4);
    let mut cfg = json!({"_class_name":"EDMDPMSolverMultistepScheduler","sigma_min":0.3,"sigma_max":500.0,"sigma_schedule":"exponential","sigma_data":1.0,"prediction_type":"v_prediction"});
    let file = "scheduler/scheduler_config.json";
    write(root.path(), file, cfg.clone());
    let build = || {
        import_conditioned_stable_audio(
            root.path(),
            3,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };

    let mut engine = supplied(&root.path().join("conditioned"), build()?)?;
    let mut render = |steps: Option<i64>| -> Result<_> {
        let mut req: Inputs = [
            ("noise".into(), noise_input()?),
            (
                "global_hidden_states".into(),
                Argument::Tensor(NativeTensor::from_f32(&[2, 1, 6], &values(12))?),
            ),
            (
                "encoder_hidden_states".into(),
                Argument::Tensor(NativeTensor::from_f32(&[2, 3, 10], &values(60))?),
            ),
        ]
        .into();
        if let Some(n) = steps {
            req = integer(req, "steps", n)?;
        }
        let outputs = engine.run(req)?;
        let wave = &outputs["audio"];
        assert_eq!(wave.shape, [1, 2, 46]);
        let pcm = wave.to_vec_f32();
        assert!(pcm.iter().all(|v| v.is_finite()));
        Ok(pcm)
    };
    let first = render(None)?;
    assert_ne!(first, render(Some(1))?);
    assert!(render(Some(0)).is_err());
    assert_eq!(first, render(Some(3))?);
    cfg["algorithm_type"] = json!("sde-dpmsolver++");
    write(root.path(), file, cfg);
    assert!(build().is_err());
    Ok(())
}

// Diffusers 0.35.2 AutoencoderOobleck.decode with distinct_weights.
// The odd first stride drops one sample before the even stride doubles it.
#[test]
fn oobleck_decodes_dynamic_stereo_and_exports_wav() -> Result<()> {
    for (dtype, modern) in [("F32", false), ("F16", true), ("BF16", false)] {
        let root = tempdir()?;
        let dir = root.path().join("vae");
        let mut cfg = oobleck(&dir, dtype, modern, 2);
        let build = || {
            import_oobleck_decoder(
                &dir,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        };
        use nxrt_engine::application::{ApplicationModel, Argument, Tensor, TensorEntry};
        let product = build()?;
        check_components(&product);
        let path = root.path().join("decoder");
        nxrt_model_io::program::write(
            &product,
            &path,
            ModelFormat::Binary,
            WeightExport::External,
        )?;
        let mut engine = ApplicationModel::open_tensors(
            &path,
            Default::default(),
            TensorEntry::Program("decode".into()),
        )?;
        for (frames, samples) in [(2, 10), (3, 16), (2, 10)] {
            let args = || -> Result<_> {
                Ok([(
                    "latent".into(),
                    Argument::Tensor(Tensor::from_f32(&[1, 2, frames], &values(frames * 2))?),
                )]
                .into())
            };
            let outputs = engine.run(args()?)?;
            let wave = &outputs["audio"];
            assert_eq!(wave.shape, [1, 2, samples]);
            let data = wave.to_vec_f32();
            assert!(data.iter().all(|v| v.is_finite()));
            let expected = if frames == 2 {
                [0.053935345, 0.037688784, -0.058920085, -0.11654045]
            } else {
                [0.054130927, 0.03767056, -0.059006352, -0.11646006]
            };
            for (i, v) in [0, samples - 1, samples, data.len() - 1]
                .into_iter()
                .zip(expected)
            {
                assert!(
                    (data[i] - v).abs() < 2e-5,
                    "{dtype} at {i}: {} vs {v}",
                    data[i]
                );
            }
            let wav = engine.render_audio("wav", args()?)?;
            assert_eq!((wav.channels, wav.sample_rate_hz), (2, 16000));
            assert_eq!(&wav.bytes[..4], b"RIFF");
        }
        cfg["downsampling_ratios"] = json!([2, 4]);
        write(&dir, "config.json", cfg);
        assert!(build().is_err());
    }
    Ok(())
}

#[test]
fn stable_audio_text_and_window_share_the_sampler() -> Result<()> {
    let root = with_global(20);
    let path = root.path();
    let flow = flow_text_snapshot()?;
    for dir in ["tokenizer", "text_encoder"] {
        fs::rename(flow.path().join(format!("{dir}_2")), path.join(dir))?;
    }
    write(
        path,
        "model_index.json",
        json!({"_class_name":"StableAudioPipeline","text_encoder":["transformers","T5EncoderModel"],"tokenizer":["transformers","T5TokenizerFast"],"transformer":["diffusers","StableAudioDiTModel"],"scheduler":["diffusers","EDMDPMSolverMultistepScheduler"],"vae":["diffusers","AutoencoderOobleck"],"projection_model":["stable_audio","StableAudioProjectionModel"]}),
    );
    write(
        path,
        "scheduler/scheduler_config.json",
        json!({"_class_name":"EDMDPMSolverMultistepScheduler","sigma_min":0.3,"sigma_max":500.0,"sigma_schedule":"exponential","sigma_data":1.0,"prediction_type":"v_prediction"}),
    );
    write(
        path,
        "projection_model/config.json",
        json!({"_class_name":"StableAudioProjectionModel","text_encoder_dim":32,"conditioning_dim":10,"min_value":0,"max_value":0.003}),
    );
    named_weights(
        &path.join("projection_model/diffusion_pytorch_model.safetensors"),
        "F32",
        distinct_weights,
        |t| {
            t("text_projection.weight", &[10, 32]);
            t("text_projection.bias", &[10]);
            for name in ["start", "end"] {
                let n = format!("{name}_number_conditioner.time_positional_embedding");
                t(&format!("{n}.0.weights"), &[128]);
                t(&format!("{n}.1.weight"), &[10, 257]);
                t(&format!("{n}.1.bias"), &[10]);
            }
        },
    );
    oobleck(&path.join("vae"), "F32", true, 4);
    let build = |tokens| {
        let mut opts = media_options(NoiseInput::Supplied, 1, 3);
        opts.latent_height = None;
        opts.latent_width = None;
        opts.t5_tokens = std::num::NonZeroUsize::new(tokens);

        let DiffusersExport::Program(model) =
            crate::import_diffusers(path, Arc::new(Admission), opts)?
        else {
            panic!("expected audio programs")
        };
        Ok::<_, anyhow::Error>(*model)
    };
    let model = build(0)?;
    let disabled = nxrt_engine::EngineConfig {
        disabled_workflow_drivers: [nxrt_metadata::program::prompts::CONTRACT.to_owned()].into(),
        ..Default::default()
    };
    let mut raw = ApplicationModel::from_product(
        &model,
        disabled,
        Some(TensorEntry::Program("supplied".into())),
    )?;
    assert!(raw.prompts("supplied_prompts").is_err());
    let mut engine = supplied(&path.join("stable"), model)?;
    assert!(engine.prompts("seeded_prompts").is_err());
    let encoder = engine.prompts("supplied_prompts")?;
    let request = |text: &str| -> Result<_> {
        let mut args = encoder.encode(text, None)?;
        args.insert("noise".into(), noise_input()?);
        Ok(args)
    };
    let negative = |mut args: Inputs, text: &str| -> Result<_> {
        args.extend(encoder.encode("ab", Some(text))?);
        Ok(args)
    };
    let window = |a, b| {
        integer(
            integer(request("ab")?, "start_sample", a)?,
            "audio_samples",
            b - a,
        )
    };
    let wav = engine.render_audio("supplied", request("ab")?)?;
    assert_eq!(&wav.bytes[..4], b"RIFF");
    assert_eq!(wav.bytes.len(), 44 + 92 * 2);
    assert_eq!(
        raw.render_audio("supplied", request("ab")?)?.bytes,
        wav.bytes
    );
    let mut render = |req| -> Result<_> {
        let outputs = engine.run(req)?;
        let pcm = outputs["audio"].to_vec_f32();
        assert!(pcm.iter().all(|x| x.is_finite()));
        Ok(pcm)
    };
    let full = render(request("ab")?)?;
    assert_eq!(full.len(), 92);
    assert_ne!(full, render(request("ba")?)?);
    assert_ne!(full, render(negative(request("ab")?, "b")?)?);
    let tokens = |req, n| integer(req, "t5_tokens", n);
    let truncated = render(tokens(request("ab")?, 2)?)?;
    assert_eq!(truncated, render(tokens(request("a")?, 2)?)?);
    assert_ne!(truncated, full);
    let paired = render(tokens(negative(window(3, 30)?, "ba")?, 2)?)?;
    assert_eq!(paired, render(tokens(negative(window(3, 30)?, "b")?, 2)?)?);
    assert_eq!(paired.len(), 54);
    for n in [0, 1, 9, i64::MAX] {
        assert!(render(tokens(request("ab")?, n)?).is_err());
    }
    assert_eq!(full, render(tokens(request("ab")?, 8)?)?);
    let short = render(window(3, 30)?)?;
    assert_eq!(short.len(), 54);
    // Diffusers 0.35.2 StableAudioPipeline, identical deterministic weights,
    // T5 Unigram prompt "ab", three steps and guidance 7.
    for (pcm, expected) in [
        (&full, [0.05435847, 0.03763361, -0.05911881, -0.11640997]),
        (&short, [0.09748919, 0.09707739, -0.16752832, -0.16741005]),
    ] {
        let n = pcm.len() / 2;
        for (i, x) in [0, n - 1, n, 2 * n - 1].into_iter().zip(expected) {
            assert!((pcm[i] - x).abs() < 2e-6, "{i}: {} vs {x}", pcm[i]);
        }
    }
    assert_ne!(short[..27], full[3..30]);
    for (a, b) in [(-1, 1), (1, 1), (4, 3), (0, 49)] {
        assert!(render(window(a, b)?).is_err());
    }
    assert_eq!(full, render(request("ab")?)?);
    let gain = |v| -> Result<_> {
        let mut args = request("ab")?;
        args.insert(
            "guidance_scale".into(),
            Argument::Tensor(NativeTensor::from_f32(&[], &[v])?),
        );
        Ok(args)
    };
    let positive = render(gain(1.)?)?;
    assert_ne!(positive, full);
    for scale in [-2., 0., 1.] {
        assert_eq!(render(negative(gain(scale)?, "b")?)?, positive);
    }
    for scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = render(gain(scale)?).unwrap_err();
        assert!(format!("{err:#}").contains("finite"), "{err:#}");
    }
    // An out-of-vocabulary negative row makes an accidental second T5
    // invocation observable even when the guidance result is discarded.
    let ids = |scale| -> Result<_> {
        let mut args = negative(gain(scale)?, "b")?;
        args.insert(
            "input_ids".into(),
            Argument::Tensor(NativeTensor::from_i64(
                &[2, 8],
                &[12345, 1, 0, 0, 0, 0, 0, 0, 3, 4, 1, 0, 0, 0, 0, 0],
            )?),
        );
        Ok(args)
    };
    assert_eq!(render(ids(1.)?)?, positive);
    assert!(render(ids(2.)?).is_err());
    assert_eq!(render(gain(7.)?)?, full);
    assert_eq!(render(gain(1.)?)?, positive);
    assert_eq!(render(window(45, 46)?)?.len(), 2);
    assert!(render(window(0, 47)?).is_err());

    // Production Stable Audio Open serializes a floating-point frame count
    // and selects cosine SDE rather than deterministic EDM.
    let index_file = "model_index.json";
    let mut index: serde_json::Value = read_json(&path.join(index_file), Limits::default())?;
    let scheduler = "CosineDPMSolverMultistepScheduler";
    index["scheduler"][1] = json!(scheduler);
    write(path, index_file, index);
    assert!(build(0).is_err());
    write(
        path,
        "scheduler/scheduler_config.json",
        json!({"_class_name":scheduler}),
    );
    let transformer = "transformer/config.json";
    let mut cfg: serde_json::Value = read_json(&path.join(transformer), Limits::default())?;
    cfg["sample_size"] = json!(8.5);
    write(path, transformer, cfg.clone());
    assert!(build(0).is_err());
    cfg["sample_size"] = json!(8.0);
    write(path, transformer, cfg);
    let cosine_dir = tempdir()?;

    let archive = cosine_dir.path().join("cosine.nxrtpackage");
    let mut cosine = supplied(&archive, build(0)?)?;
    let mut seeded_app = ApplicationModel::open_tensors(
        &archive,
        Default::default(),
        TensorEntry::Program("seeded".into()),
    )?;
    let seeded_encoder = seeded_app.prompts("seeded_prompts")?;
    let mut replay = |seed: Option<u64>, steps: i64| -> Result<_> {
        let (engine, args) = if let Some(seed) = seed {
            let mut args = seeded_encoder.encode("ab", None)?;
            args.insert(
                "seed".into(),
                Argument::Tensor(NativeTensor::from_raw(
                    nxrt_ir::DataType::Uint64,
                    vec![],
                    &seed.to_le_bytes(),
                )?),
            );
            (&mut seeded_app, args)
        } else {
            (&mut cosine, request("ab")?)
        };
        let pcm = engine.run(integer(args, "steps", steps)?)?["audio"].to_vec_f32();
        assert!(pcm.iter().all(|v| v.is_finite()));
        Ok(pcm)
    };
    let explicit = replay(None, 3)?;
    assert_ne!(explicit, full);
    let seeded = replay(Some(42), 3)?;
    assert_ne!(seeded, replay(Some(42), 1)?);
    assert_ne!(seeded, replay(Some(43), 3)?);
    assert_eq!(seeded, replay(Some(42), 3)?);
    assert_eq!(explicit, replay(None, 3)?);

    let file = "tokenizer/tokenizer_config.json";
    let mut config: serde_json::Value = read_json(&path.join(file), Limits::default())?;
    config["model_max_length"] = json!(1_000_000_000);
    write(path, file, config);
    assert!(build(0).is_err());
    build(8)?;
    Ok(())
}

#[test]
fn synthesis_windows_match_full_decode_across_odd_strides() -> Result<()> {
    use nxrt_mobius::models::diffusion::audio::oobleck::synthesis_window;
    use nxrt_session::{InferenceSession, Tensor};
    let root = tempdir()?;
    let dir = root.path().join("vae");
    oobleck(&dir, "F32", true, 2);
    let decoder = crate::audio::oobleck::decode(
        &dir,
        Limits::default(),
        WeightLimits::default(),
        dance::limits(),
        Arc::new(Admission),
    )?;
    assert!(synthesis_window(dance::limits(), 2, &[1]).is_err());
    assert!(synthesis_window(dance::limits(), 2, &[256; 8]).is_err());
    let graph = synthesis_window(dance::limits(), decoder.latent_channels, &decoder.ratios)?;
    crate::tests::quality::assert_clean(&graph);
    let mut window = InferenceSession::builder()
        .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
        .build()?;
    let model = decoder.component;
    crate::tests::quality::assert_clean(&model.graph);
    let mut vae = InferenceSession::builder()
        .model_graph_with_keyed_weights(model.graph, model.weights.keyed_files())
        .execution_provider(nxrt_ep_cpu::CpuExecutionProvider::unfused()?)
        .build()?;
    let frames = 128;
    let latent = Tensor::from_f32(&[1, 2, frames], &values(2 * frames))?;
    let full = vae.run(&[("latent", &latent)])?[0].to_vec_f32();
    let samples = frames * 6 - 2;
    assert_eq!(full.len(), 2 * samples);
    for (start, end) in [
        (0, 1),
        (357, 401),
        (360, 402),
        (samples - 13, samples),
        (0, samples),
    ] {
        let selected = window.run(&[
            ("latent", &latent),
            ("start", &Tensor::from_i64(&[], &[start as i64])?),
            ("end", &Tensor::from_i64(&[], &[end as i64])?),
        ])?;
        if end - start < samples {
            assert!(selected[0].shape[2] < frames);
        }
        let a = selected[1].to_vec_i64()[0] as usize;
        let b = selected[2].to_vec_i64()[0] as usize;
        assert_eq!(b - a, end - start);
        let decoded = vae.run(&[("latent", &selected[0])])?[0].to_vec_f32();
        for (part, reference) in decoded
            .chunks_exact(decoded.len() / 2)
            .zip(full.chunks_exact(samples))
        {
            assert_eq!(&part[a..b], &reference[start..end], "{start}..{end}");
        }
    }
    Ok(())
}
