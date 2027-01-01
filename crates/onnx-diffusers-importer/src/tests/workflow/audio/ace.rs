use super::*;
use nxrt_engine::{
    application::{ApplicationModel, Tensor as Native, TensorEntry},
    pipeline::program::{Budget, Committed},
};
use nxrt_metadata::program::Names;
use nxrt_model_io::program::{self, Product};

fn export(path: &Path, model: &Product) -> Result<()> {
    check_components(model);
    program::write(model, path, ModelFormat::Binary, WeightExport::External)
}
fn open(path: &Path, entry: &str) -> Result<ApplicationModel> {
    ApplicationModel::open_tensors(path, Default::default(), TensorEntry::Program(entry.into()))
}
fn run(app: &mut ApplicationModel, entry: &str, args: Names<Native>) -> Result<Committed> {
    app.call(
        &TensorEntry::Program(entry.into()),
        args,
        Budget {
            instructions: 1024,
            events: 0,
            bytes: 32 << 20,
        },
        &|| false,
    )
}
fn calls(product: &Product, out: &Committed) -> Names<usize> {
    let components = product.metadata().unwrap().components();
    assert_eq!(components.len(), out.invocations.len());
    components
        .iter()
        .zip(&out.invocations)
        .map(|((name, _), count)| (name.clone(), *count))
        .collect()
}
fn initial(n: usize) -> Result<Native> {
    Ok(Native::from_f32(&[1, n, 4], &values(n * 4))?)
}
fn conditions(n: usize) -> Result<Names<Native>> {
    Ok([
        ("noise".into(), initial(n)?),
        (
            "context_latents".into(),
            Native::from_f32(&[1, n, 8], &values(n * 8))?,
        ),
        (
            "encoder_hidden_states".into(),
            Native::from_f32(&[1, 3, 10], &values(30))?,
        ),
    ]
    .into())
}
fn embeddings(n: usize) -> Result<Names<Native>> {
    Ok([
        ("noise".into(), initial(n)?),
        (
            "lyric_hidden_states".into(),
            Native::from_f32(&[1, 4, 6], &values(24))?,
        ),
        (
            "text_hidden_states".into(),
            Native::from_f32(&[1, 2, 6], &values(12))?,
        ),
    ]
    .into())
}

fn checkpoint(dtype: &str) -> TempDir {
    let root = tempdir().unwrap();
    write(
        root.path(),
        "transformer/config.json",
        json!({"_class_name":"AceStepTransformer1DModel","hidden_size":16,"intermediate_size":24,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"in_channels":12,"audio_acoustic_hidden_dim":4,"patch_size":2,"rope_theta":1000000.0,"attention_bias":false,"attention_dropout":0.0,"rms_norm_eps":1e-6,"sliding_window":1,"layer_types":null,"encoder_hidden_size":10,"is_turbo":false,"model_version":null}),
    );
    named_weights(
        &root
            .path()
            .join("transformer/diffusion_pytorch_model.safetensors"),
        dtype,
        |name, n| {
            let mut v = values(n);
            if name.starts_with("layers.1.") || name.starts_with("time_embed_r.") {
                for f in &mut v {
                    *f *= -0.75;
                }
            }
            v
        },
        |tensor| {
            tensor("scale_shift_table", &[1, 2, 16]);
            for i in 0..2 {
                let n = format!("layers.{i}");
                tensor(&format!("{n}.scale_shift_table"), &[1, 6, 16]);
                for key in ["self_attn", "cross_attn"] {
                    let a = format!("{n}.{key}");
                    tensor(&format!("{a}_norm.weight"), &[16]);
                    for axis in ["q", "k"] {
                        tensor(&format!("{a}.norm_{axis}.weight"), &[8]);
                    }
                    for axis in ["to_q", "to_out.0"] {
                        tensor(&format!("{a}.{axis}.weight"), &[16, 16]);
                    }
                    for axis in ["to_k", "to_v"] {
                        tensor(&format!("{a}.{axis}.weight"), &[8, 16]);
                    }
                }
                tensor(&format!("{n}.mlp_norm.weight"), &[16]);
                for key in ["gate", "up"] {
                    tensor(&format!("{n}.mlp.{key}_proj.weight"), &[24, 16]);
                }
                tensor(&format!("{n}.mlp.down_proj.weight"), &[16, 24]);
            }
            tensor("norm_out.weight", &[16]);
            tensor("proj_in_conv.weight", &[16, 12, 2]);
            tensor("proj_in_conv.bias", &[16]);
            tensor("proj_out_conv.weight", &[16, 4, 2]);
            tensor("proj_out_conv.bias", &[4]);
            let mut linear = |n: &str, i, o| {
                tensor(&format!("{n}.weight"), &[o, i]);
                tensor(&format!("{n}.bias"), &[o]);
            };
            linear("condition_embedder", 10, 16);
            for n in ["time_embed", "time_embed_r"] {
                linear(&format!("{n}.linear_1"), 256, 16);
                linear(&format!("{n}.linear_2"), 16, 16);
                linear(&format!("{n}.time_proj"), 16, 96);
            }
        },
    );
    root
}

const ODD: [f32; 56] = [
    -1.138661, -1.401495, 0.018692, 0.617493, -1.470769, -0.710677, -0.001093, 0.103475, -1.275415,
    -1.576097, -0.083499, 0.575481, -1.522769, -0.835277, -0.080874, 0.077538, -1.169446,
    -1.369069, 0.095002, 0.738114, -1.439096, -0.649148, 0.089999, 0.217264, -1.262491, -1.503354,
    -0.033195, 0.616727, 0.213282, -0.410337, -0.868158, -0.320294, 0.101782, -1.02396, -0.78849,
    0.001938, 0.254616, -0.315606, -0.772927, -0.257907, 0.108918, -0.9144, -0.707588, 0.067375,
    0.140072, -0.416427, -0.823483, -0.321953, -0.026218, -0.957898, -0.765201, 0.00402, 0.217561,
    -0.39009, -0.839111, -0.3027,
];
const EVEN: [f32; 64] = [
    -1.13825, -1.401466, 0.018598, 0.617288, -1.47042, -0.710711, -0.001247, 0.103261, -1.275041,
    -1.576054, -0.083568, 0.575308, -1.522455, -0.83529, -0.080999, 0.077351, -1.17166, -1.370331,
    0.094335, 0.737824, -1.441078, -0.650117, 0.089634, 0.217297, -1.317333, -1.505165, -0.012118,
    0.663063, -1.550385, -0.774067, 0.000678, 0.160822, 0.126425, -0.547248, -0.723443, -0.220896,
    -0.02531, -0.862829, -0.660189, 0.08643, 0.203383, -0.366199, -0.885348, -0.405157, -0.008347,
    -1.003241, -0.843588, -0.097661, 0.281327, -0.365166, -0.900898, -0.348339, 0.143733,
    -1.057216, -0.820713, -0.013071, 0.238182, -0.264198, -0.876997, -0.3179996, 0.127272,
    -1.027723, -0.802404, 0.009644,
];

// Diffusers 0fe91f0, layer 0 has a bidirectional radius of one and layer 1
// attends globally. Distinct second timestep weights exercise the t-r branch.
#[test]
fn native_ace_step_handles_aligned_and_padded_audio() -> Result<()> {
    let mut comparisons = References::default();
    let root = checkpoint("F32");
    let dir = root.path().join("transformer");
    let build = || {
        import_ace_step(
            &dir,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    let component = build()?;
    let windows = component
        .graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "Attention")
        .map(|n| {
            assert_eq!(
                n.inputs().len(),
                3,
                "window attributes should avoid a dense mask"
            );
            ["left_window_size", "right_window_size"]
                .map(|a| n.attr(a).and_then(nxrt_ir::Attribute::as_int))
        })
        .collect::<Vec<_>>();
    assert_eq!(windows.len(), 4);
    assert_eq!(windows.iter().filter(|w| **w == [Some(1); 2]).count(), 1);
    assert_eq!(windows.iter().filter(|w| **w == [None; 2]).count(), 3);
    let mut engine = package(root.path(), component.into_transformer()?)?;
    for (n, expected) in [(7, &ODD[..]), (8, &EVEN[..])] {
        let req = audio_request(n)?;
        let actual = engine
            .run_pipeline_outputs(req)?
            .aggregate("velocity")
            .unwrap()
            .to_vec_f32()?;
        assert_eq!(actual.len(), expected.len());
        comparisons.compare(&actual, expected, 2e-5, format_args!("length {n}"));
    }
    let cfg: Value = read_json(&dir.join("config.json"), Limits::default())?;
    for (key, bad) in [
        ("layer_types", json!(["full_attention"])),
        ("layer_types", json!(["sliding_attention", "unknown"])),
        ("encoder_hidden_size", json!(12)),
        ("num_key_value_heads", json!(3)),
    ] {
        let mut changed = cfg.clone();
        changed[key] = bad;
        write(&dir, "config.json", changed);
        assert!(build().is_err(), "{key}");
    }
    comparisons.finish()
}

fn audio_request(n: usize) -> Result<PipelineGenerateRequest> {
    Ok(PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![]),
        options: Default::default(),
    })
    .with_input(
        "sample",
        Tensor::from_slice_f32(&values(8 * n), &[2, n as i64, 4])?,
    )
    .with_input(
        "context_latents",
        Tensor::from_slice_f32(&values(16 * n), &[2, n as i64, 8])?,
    )
    .with_input("timestep", Tensor::from_slice_f32(&[0.43, 0.72], &[2])?)
    .with_input("timestep_r", Tensor::from_slice_f32(&[0.43, 0.15], &[2])?)
    .with_input(
        "encoder_hidden_states",
        Tensor::from_slice_f32(&values(60), &[2, 3, 10])?,
    ))
}

#[test]
fn low_precision_audio_keeps_float_request_ports() -> Result<()> {
    use nxrt_ir::DataType;
    for (dtype, precision, tolerance) in [
        ("BF16", DataType::BFloat16, 0.025),
        ("F16", DataType::Float16, 0.004),
    ] {
        let root = checkpoint(dtype);
        let component = import_ace_step(
            &root.path().join("transformer"),
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )?;
        let graph = &component.graph;
        for port in graph.inputs().iter().chain(graph.outputs()) {
            assert_eq!(graph.value(*port).dtype(), DataType::Float32);
        }
        for op in ["Gemm", "Attention"] {
            let inputs = graph
                .nodes()
                .values()
                .filter(|node| node.op_type == op)
                .map(|node| graph.value(node.input_values().next().unwrap()).dtype())
                .collect::<Vec<_>>();
            assert!(!inputs.is_empty(), "missing {op}");
            assert!(inputs.iter().all(|&dt| dt == precision), "{op}: {inputs:?}");
        }
        let mut engine = package(root.path(), component.into_transformer()?)?;
        for (n, expected) in [(7, &ODD[..]), (8, &EVEN[..])] {
            let actual = engine
                .run_pipeline_outputs(audio_request(n)?)?
                .aggregate("velocity")
                .unwrap()
                .to_vec_f32()?;
            assert_eq!(actual.len(), 8 * n);
            for (i, (got, want)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (got - want).abs() <= tolerance,
                    "{dtype} length {n} at {i}: {got} vs {want}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn ace_waveform_reloads_one_program_for_multiple_lengths_and_steps() -> Result<()> {
    let dir = checkpoint("F32");
    let root = dir.path();
    let file = "transformer/config.json";
    let mut cfg: serde_json::Value = serde_json::from_slice(&fs::read(root.join(file))?)?;
    let scheduler = json!({"_class_name":"FlowMatchEulerDiscreteScheduler","num_train_timesteps":1,"shift":1.0,"use_dynamic_shifting":false});
    write(root, "scheduler/scheduler_config.json", scheduler.clone());
    oobleck(&root.join("vae"), "F32", true, 4);
    let build = || {
        import_conditioned_ace_step(
            root,
            2,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    assert!(build().is_err());
    cfg["is_turbo"] = json!(true);
    write(root, file, cfg);
    let product = build()?;
    let path = root.join("conditioned");
    export(&path, &product)?;
    let mut engine = open(&path, "conditions")?;
    let mut previous = None;
    for (n, steps) in [(8usize, None), (9, Some(3i64)), (8, Some(1)), (8, Some(2))] {
        let mut args = conditions(n)?;
        if let Some(v) = steps {
            args.insert("steps".into(), Native::from_i64(&[], &[v])?);
        }
        let out = run(&mut engine, "conditions", args)?;
        let calls = calls(&product, &out);
        for id in ["sampling_grid", "layout", "vae", "normalize"] {
            assert_eq!(calls[id], 1, "{id}");
        }
        for id in ["prepare", "transformer", "solver"] {
            assert_eq!(calls[id], steps.unwrap_or(2) as usize, "{id}");
        }
        let audio = &out.values["audio"];
        assert_eq!(audio.shape, [1, 2, 6 * n - 2]);
        let pcm = audio.to_vec_f32();
        assert!(pcm.iter().all(|x| x.is_finite()));
        assert!((pcm.iter().copied().map(f32::abs).fold(0., f32::max) - 0.89125094).abs() < 1e-5);
        let wav = engine.audio("conditions")?.encode_buffered(audio, 4096)?;
        assert_eq!((wav.channels, wav.sample_rate_hz), (2, 16000));
        match steps {
            None => previous = Some(pcm),
            Some(1) => assert_ne!(Some(pcm), previous),
            Some(2) => assert_eq!(Some(pcm), previous),
            _ => {}
        }
    }
    let mut invalid = scheduler;
    invalid["shift"] = json!(3.);
    write(root, "scheduler/scheduler_config.json", invalid);
    assert!(build().is_err());
    Ok(())
}

fn conditioned_checkpoint() -> Result<TempDir> {
    let dir = checkpoint("F32");
    let root = dir.path();
    let cfg = json!({"_class_name":"AceStepConditionEncoder","hidden_size":10,"intermediate_size":12,
       "text_hidden_dim":6,"timbre_hidden_dim":4,"num_attention_heads":1,"num_key_value_heads":1,
       "head_dim":10,"num_lyric_encoder_hidden_layers":2,"num_timbre_encoder_hidden_layers":1,
       "rope_theta":10000.,"sliding_window":1,"rms_norm_eps":1e-6,"attention_bias":false,
       "layer_types":["full_attention","sliding_attention"]});
    write(root, "condition_encoder/config.json", cfg);
    let path = root.join("condition_encoder");
    named_weights(
        &path.join("diffusion_pytorch_model.safetensors"),
        "F32",
        |_, n| values(n),
        |tensor| {
            tensor("text_projector.weight", &[10, 6]);
            tensor("silence_latent", &[1, 6, 4]);
            tensor("null_condition_emb", &[1, 1, 10]);
            tensor("timbre_encoder.special_token", &[1, 1, 10]);
            for (n, width, layers) in [("lyric_encoder", 6, 2), ("timbre_encoder", 4, 1)] {
                tensor(&format!("{n}.embed_tokens.weight"), &[10, width]);
                tensor(&format!("{n}.embed_tokens.bias"), &[10]);
                tensor(&format!("{n}.norm.weight"), &[10]);
                for i in 0..layers {
                    let l = format!("{n}.layers.{i}");
                    for key in [
                        "input_layernorm",
                        "post_attention_layernorm",
                        "self_attn.norm_q",
                        "self_attn.norm_k",
                    ] {
                        tensor(&format!("{l}.{key}.weight"), &[10]);
                    }
                    for key in ["to_q", "to_k", "to_v", "to_out.0"] {
                        tensor(&format!("{l}.self_attn.{key}.weight"), &[10, 10]);
                    }
                    for key in ["up", "gate"] {
                        tensor(&format!("{l}.mlp.{key}_proj.weight"), &[12, 10]);
                    }
                    tensor(&format!("{l}.mlp.down_proj.weight"), &[10, 12]);
                }
            }
        },
    );
    let file = "transformer/config.json";
    let mut cfg: serde_json::Value = serde_json::from_slice(&fs::read(root.join(file))?)?;
    cfg["is_turbo"] = json!(true);
    write(root, file, cfg);
    write(
        root,
        "scheduler/scheduler_config.json",
        json!({"_class_name":"FlowMatchEulerDiscreteScheduler","num_train_timesteps":1,"shift":1.0,"use_dynamic_shifting":false}),
    );
    let mut vae = oobleck(&root.join("vae"), "F32", true, 4);
    vae["sampling_rate"] = json!(1);
    write(root, "vae/config.json", vae);
    Ok(dir)
}
#[test]
fn ace_conditioning_packs_unpadded_sequences_and_repeats_silence() -> Result<()> {
    let dir = conditioned_checkpoint()?;
    let root = dir.path();
    let path = root.join("condition_encoder");
    let encode = |frames| {
        crate::audio::ace::conditions(
            &path,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
            frames,
        )
    };
    assert!(encode(7).is_err());
    let stage = encode(5)?;
    let tmp = tempdir()?;
    let mut encoder = package(tmp.path(), stage.into_transformer()?)?;
    let request = |n: usize| -> Result<_> {
        Ok(
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input(
                    "noise",
                    Tensor::from_slice_f32(&values(n * 4), &[1, n as i64, 4])?,
                )
                .with_input(
                    "lyric_hidden_states",
                    Tensor::from_slice_f32(&values(24), &[1, 4, 6])?,
                )
                .with_input(
                    "text_hidden_states",
                    Tensor::from_slice_f32(&values(12), &[1, 2, 6])?,
                ),
        )
    };
    let out = encoder.run_pipeline_outputs(request(9)?)?;
    let context = out.aggregate("context_latents").unwrap().to_vec_f32()?;
    let silence = values(24);
    assert_eq!(context.len(), 72);
    for (i, row) in context.chunks_exact(8).enumerate() {
        let start = i % 6 * 4;
        assert_eq!(row[..4], silence[start..start + 4]);
        assert_eq!(row[4..], [1.; 4]);
    }
    // Diffusers 0.44.0 with the same weights and one five-frame reference.
    let hidden = out.aggregate("encoder_hidden_states").unwrap();
    assert_eq!(hidden.shape(), [1, 7, 10]);
    let packed = hidden.to_vec_f32()?;
    for (i, v) in [
        (0usize, -0.1274451f32),
        (3usize, 0.02909628f32),
        (12usize, 0.06050094f32),
        (23usize, 0.2730969f32),
        (37usize, 0.02338736f32),
        (40usize, 0.0004240208f32),
        (43usize, 0.3577807f32),
        (47usize, 0.05047301f32),
        (50usize, 0.2646484f32),
        (62usize, 0.0009765625f32),
        (69usize, -0.06640625f32),
    ] {
        assert!(
            (packed[i] - v).abs() < 2e-5,
            "lane {i}: {} vs {v}",
            packed[i]
        );
    }
    let model = import_ace_step_from_embeddings(
        root,
        2,
        Limits::default(),
        WeightLimits::default(),
        dance::limits(),
        Arc::new(Admission),
    )?;
    let path = root.join("embeddings");
    export(&path, &model)?;
    let mut engine = open(&path, "embeddings")?;
    for n in [4, 9] {
        let out = run(&mut engine, "embeddings", embeddings(n)?)?;
        assert_eq!(out.values["audio"].shape, [1, 2, 6 * n - 2]);
        let calls = calls(&model, &out);
        assert_eq!(calls["condition_encoder"], 1);
        assert_eq!(calls["transformer"], 2);
        assert_eq!(calls["vae"], 1);
    }
    Ok(())
}

mod tokens;
