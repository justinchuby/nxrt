use super::*;
fn ids(last: i64) -> Result<Names<Native>> {
    Ok([
        (
            "caption_ids".into(),
            Native::from_i64(&[1, 3], &[0, 3, last])?,
        ),
        ("lyric_ids".into(), Native::from_i64(&[1, 2], &[1, 2])?),
    ]
    .into())
}
fn tokens(frames: usize, last: i64) -> Result<Names<Native>> {
    let mut args = ids(last)?;
    args.insert("noise".into(), initial(frames)?);
    Ok(args)
}
fn seeded(n: i64, seed: u64) -> Result<Names<Native>> {
    let mut args = ids(2)?;
    args.insert(
        "seed".into(),
        Native::from_raw(nxrt_ir::DataType::Uint64, vec![], &seed.to_le_bytes())?,
    );
    args.insert("audio_samples".into(), Native::from_i64(&[], &[n])?);
    Ok(args)
}

fn token_checkpoint() -> Result<TempDir> {
    let dir = conditioned_checkpoint()?;
    let root = dir.path();
    write(
        root,
        "text_encoder/config.json",
        json!({"model_type":"qwen3","architectures":["Qwen3Model"],"hidden_size":6,"intermediate_size":12,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,"num_hidden_layers":1,"vocab_size":12,"max_position_embeddings":64,"rms_norm_eps":1e-6,"rope_parameters":{"rope_type":"default","rope_theta":1000000.0},"tie_word_embeddings":true,"hidden_act":"silu","attention_bias":false,"use_sliding_window":false,"dtype":"float32"}),
    );
    named_weights(
        &root.join("text_encoder/model.safetensors"),
        "F32",
        |_, n| values(n),
        |tensor| {
            tensor("embed_tokens.weight", &[12, 6]);
            tensor("layers.0.self_attn.q_proj.weight", &[8, 6]);
            tensor("layers.0.self_attn.k_proj.weight", &[4, 6]);
            tensor("layers.0.self_attn.v_proj.weight", &[4, 6]);
            tensor("layers.0.self_attn.o_proj.weight", &[6, 8]);
            tensor("layers.0.self_attn.q_norm.weight", &[4]);
            tensor("layers.0.self_attn.k_norm.weight", &[4]);
            tensor("layers.0.mlp.gate_proj.weight", &[12, 6]);
            tensor("layers.0.mlp.up_proj.weight", &[12, 6]);
            tensor("layers.0.mlp.down_proj.weight", &[6, 12]);
            tensor("layers.0.input_layernorm.weight", &[6]);
            tensor("layers.0.post_attention_layernorm.weight", &[6]);
            tensor("norm.weight", &[6]);
        },
    );
    Ok(dir)
}

#[test]
fn ace_tokens_replay_aligned_and_partial_patches_through_one_package() -> Result<()> {
    let dir = token_checkpoint()?;
    let model = import_ace_step_from_tokens(
        dir.path(),
        8,
        Limits::default(),
        WeightLimits::default(),
        dance::limits(),
        Arc::new(Admission),
    )?;
    let path = dir.path().join("tokens");
    export(&path, &model)?;
    let mut engine = open(&path, "tokens")?;
    // Transformers Qwen3Model and Diffusers 0.44.0 in FP32 with the same
    // deterministic weights, eight shifted Euler steps and -1 dBFS peak.
    // Check both channels after changing lengths and revisiting an odd clip.
    let cases = [
        (
            8,
            [0.5155135, 0.19953683, -0.8883048, -0.61722106, -0.18067637],
        ),
        (
            9,
            [0.5159058, 0.19953756, -0.888579, -0.61722004, -0.181327],
        ),
        (
            10,
            [
                0.51591706,
                0.19953957,
                -0.88857883,
                -0.61721843,
                -0.18184333,
            ],
        ),
    ];
    for (frames, expected) in cases.into_iter().chain([cases[1]]) {
        let outputs = run(&mut engine, "tokens", tokens(frames, 2)?)?;
        let wave = &outputs.values["audio"];
        let n = frames * 6 - 2;
        assert_eq!(wave.shape, [1, 2, n]);
        let pcm = wave.to_vec_f32();
        let mean = pcm.iter().sum::<f32>() / pcm.len() as f32;
        for (actual, reference) in [pcm[17], pcm[n - 1], pcm[n + 17], pcm[2 * n - 1], mean]
            .into_iter()
            .zip(expected)
        {
            assert!(
                (actual - reference).abs() < 3e-6,
                "{frames} frames: {actual} vs {reference}"
            );
        }
        let calls = calls(&model, &outputs);
        assert_eq!(calls["transformer"], 8);
        assert_eq!(calls["solver"], 8);
        assert_eq!(calls["vae"], 1);
    }
    Ok(())
}

#[test]
fn ace_tokens_match_reference_embeddings_in_one_package() -> Result<()> {
    let dir = token_checkpoint()?;
    let root = dir.path();
    let model = import_ace_step_from_tokens(
        root,
        2,
        Limits::default(),
        WeightLimits::default(),
        dance::limits(),
        Arc::new(Admission),
    )?;
    let path = root.join("bundle");
    export(&path, &model)?;
    let mut full = open(&path, "tokens")?;
    let mut supplied = open(&path, "embeddings")?;
    // Transformers Qwen3Model on [0,3,2]. The query width (8) exceeds hidden width (6).
    let caption = [
        0.2558758f32,
        0.3278674f32,
        0.1630769f32,
        0.1492997f32,
        0.23183f32,
        0.03087166f32,
        -0.4100814f32,
        0.3084229f32,
        0.1208829f32,
        0.1648458f32,
        0.165242f32,
        0.0492461f32,
        -0.1700538f32,
        -0.1525023f32,
        -0.2292153f32,
        -0.1857383f32,
        -0.1684298f32,
        -0.1776973f32,
    ];
    let mut tokens_in = tokens(9, 2)?;
    tokens_in.insert("steps".into(), Native::from_i64(&[], &[3])?);
    let features = [
        ("noise".into(), initial(9)?),
        ("steps".into(), Native::from_i64(&[], &[3])?),
        (
            "text_hidden_states".into(),
            Native::from_f32(&[1, 3, 6], &caption)?,
        ),
        (
            "lyric_hidden_states".into(),
            Native::from_f32(&[1, 2, 6], &values(72)[6..18])?,
        ),
    ]
    .into();
    let outputs = run(&mut full, "tokens", tokens_in)?;
    let actual = outputs.values["audio"].to_vec_f32();
    let wav = full
        .audio("tokens")?
        .encode_buffered(&outputs.values["audio"], 4096)?;
    // The miniature conditioned checkpoint declares a 1 Hz sample rate.
    assert_eq!((wav.channels, wav.sample_rate_hz), (2, 1));
    assert_eq!(&wav.bytes[..4], b"RIFF");
    assert_eq!(wav.bytes.len(), 44 + actual.len() * 2);
    let supplied_out = run(&mut supplied, "embeddings", features)?;
    assert_eq!(calls(&model, &supplied_out)["text_encoder"], 0);
    let expected = supplied_out.values["audio"].to_vec_f32();
    assert_eq!(actual.len(), 104);
    assert_eq!(expected.len(), actual.len());
    for (x, y) in actual.iter().zip(expected) {
        assert!((x - y).abs() < 2e-5, "{x} vs {y}");
    }
    let calls = calls(&model, &outputs);
    for key in [
        "text_encoder",
        "condition_encoder",
        "sampling_grid",
        "layout",
        "vae",
        "normalize",
    ] {
        assert_eq!(calls[key], 1);
    }
    for key in ["prepare", "transformer", "solver"] {
        assert_eq!(calls[key], 3, "{key}");
    }
    // Expose the intermediate tensors only in a second diagnostic package.
    use nxrt_metadata::program::{Dim, Document, Emit, Mode, Operand, Step};
    let tmp = tempdir()?;
    let path = tmp.path().join("trace");
    export(&path, &model)?;
    let file = path.join("portable/inference_metadata.json");
    let mut doc: Document = serde_json::from_slice(&fs::read(&file)?)?;
    let program = doc.programs.get_mut("tokens").unwrap();
    let encoder = program
        .body
        .iter()
        .find_map(|s| match s {
            Step::Invoke(call) if call.component == "text_encoder" => Some(call.outputs.clone()),
            _ => None,
        })
        .unwrap();
    for (name, key) in [
        ("text_hidden_states", "hidden_states"),
        ("lyric_hidden_states", "auxiliary_embeddings"),
    ] {
        let mut port = program.outputs["audio"].clone();
        port.shape = vec![
            Dim::Fixed(1),
            Dim::Symbol(format!("{name}_tokens")),
            Dim::Fixed(6),
        ];
        program.outputs.insert(name.into(), port);
        program.body.push(Step::Emit(Emit {
            output: name.into(),
            value: Some(Operand::Name(encoder[key].clone())),
            mode: Mode::Replace,
            axis: None,
            parameters: None,
        }));
    }
    fs::write(
        file,
        serde_json::to_vec(doc.check(Default::default())?.document())?,
    )?;
    let mut traced = open(&path, "tokens")?;
    for last in [2, 7] {
        let out = run(&mut traced, "tokens", tokens(9, last)?)?;
        let text = out.values["text_hidden_states"].to_vec_f32();
        assert_eq!(text.len(), 18);
        let len = if last == 2 { 18 } else { 12 };
        for (x, y) in text[..len].iter().zip(caption) {
            assert!((x - y).abs() < 2e-5, "{x} vs {y}");
        }
        assert_eq!(
            out.values["lyric_hidden_states"].to_vec_f32(),
            values(72)[6..18]
        );
    }
    Ok(())
}

#[test]
fn ace_seed_draws_complete_patches_and_crops_before_normalizing() -> Result<()> {
    let dir = token_checkpoint()?;
    let build = |limit| {
        import_seeded_ace_step(
            dir.path(),
            2,
            limit,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )
    };
    assert!(build(0).is_err());
    assert!(build(usize::MAX).is_err());
    let model = build(58)?;
    let path = dir.path().join("bundle");
    export(&path, &model)?;
    let mut engine = open(&path, "seeded")?;
    let mut render = |n: i64, seed: u64| -> Result<_> {
        let out = run(&mut engine, "seeded", seeded(n, seed)?)?;
        let wave = &out.values["audio"];
        assert_eq!(wave.shape, [1, 2, n as usize]);
        let pcm = wave.to_vec_f32();
        assert!(pcm.iter().all(|x| x.is_finite()));
        let peak = pcm.iter().map(|x| x.abs()).fold(0f32, f32::max);
        assert!((peak - 10f32.powf(-1. / 20.)).abs() < 1e-6);
        let calls = calls(&model, &out);
        for stage in [
            "draw_noise",
            "crop",
            "text_encoder",
            "condition_encoder",
            "vae",
            "normalize",
        ] {
            assert_eq!(calls[stage], 1);
        }
        Ok(pcm)
    };
    // The odd decoder stride loses two samples. Eight frames yield 46
    // samples and the next whole patch (ten frames) yields 58.
    let first = render(47, 42)?;
    let full = render(58, 42)?;
    for channel in 0..2 {
        let a = &first[channel * 47..(channel + 1) * 47];
        let b = &full[channel * 58..channel * 58 + 47];
        for (x, y) in a.iter().zip(b) {
            assert!((x * b[0] - y * a[0]).abs() < 1e-6);
        }
    }
    render(46, 42)?;
    render(1, 42)?;
    assert_ne!(first, render(47, 43)?);
    for n in [-1, 0, 59, i64::MAX] {
        assert!(render(n, 42).is_err());
    }
    assert_eq!(first, render(47, 42)?);
    Ok(())
}

// Compare actual executions in separate processes. No source files or live
// weight mappings survive into the reader. A missing child test is a failure.
#[test]
fn all_ace_entries_survive_relocation() -> Result<()> {
    const REOPEN: &str = "NXRT_TEST_ACE_REOPEN";
    const ENTRIES: [&str; 4] = ["conditions", "embeddings", "tokens", "seeded"];
    fn evaluate(
        model: &mut ApplicationModel,
        entry: &str,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<usize>)> {
        let inputs = match entry {
            "conditions" => conditions(9)?,
            "embeddings" => embeddings(9)?,
            "tokens" => tokens(9, 2)?,
            "seeded" => seeded(47, 42)?,
            _ => unreachable!(),
        };
        let result = run(model, entry, inputs)?;
        assert_eq!(result.values.len(), 1);
        let waveform = &result.values["audio"];
        let bytes = waveform
            .to_vec_f32()
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let wav = model.audio(entry)?.encode_buffered(waveform, 4096)?;
        Ok((bytes, wav.bytes, result.invocations))
    }
    if let Some(path) = std::env::var_os(REOPEN) {
        let path = Path::new(&path);
        for entry in ENTRIES {
            let mut model = open(path, entry)?;
            let (wave, wav, calls) = evaluate(&mut model, entry)?;
            assert_eq!(wave, fs::read(path.with_extension(format!("{entry}.f32")))?);
            assert_eq!(wav, fs::read(path.with_extension(format!("{entry}.wav")))?);
            assert_eq!(
                calls,
                serde_json::from_slice::<Vec<usize>>(&fs::read(
                    path.with_extension(format!("{entry}.json"))
                )?)?
            );
        }
        println!("verified all ACE entries");
        return Ok(());
    }
    let dir = tempdir()?;
    let archive = dir.path().join("moved.nxrtpackage");
    {
        let source = token_checkpoint()?;
        let product = import_seeded_ace_step(
            source.path(),
            2,
            58,
            Limits::default(),
            WeightLimits::default(),
            dance::limits(),
            Arc::new(Admission),
        )?;
        let resolved = product.metadata().unwrap();
        let doc = resolved.declaration().document();
        assert_eq!(doc.default.as_deref(), Some("seeded"));
        assert_eq!(doc.programs.len(), ENTRIES.len());
        assert_eq!(doc.interfaces.len(), ENTRIES.len());
        let file = source.path().join("audio.nxrtpackage");
        export(&file, &product)?;
        fs::rename(file, &archive)?;
        for entry in ENTRIES {
            let mut model = ApplicationModel::from_product(
                &product,
                Default::default(),
                Some(TensorEntry::Program(entry.into())),
            )?;
            let (wave, wav, calls) = evaluate(&mut model, entry)?;
            for ((component, _), count) in resolved.components().iter().zip(&calls) {
                let expected = match component.as_str() {
                    "text_encoder" => usize::from(matches!(entry, "tokens" | "seeded")),
                    "condition_encoder" => usize::from(entry != "conditions"),
                    "draw_noise" | "crop" => usize::from(entry == "seeded"),
                    "index" | "prepare" | "transformer" | "solver" => 2,
                    _ => 1,
                };
                assert_eq!(*count, expected, "{entry}.{component}");
            }
            fs::write(archive.with_extension(format!("{entry}.f32")), wave)?;
            fs::write(archive.with_extension(format!("{entry}.wav")), wav)?;
            fs::write(
                archive.with_extension(format!("{entry}.json")),
                serde_json::to_vec(&calls)?,
            )?;
        }
    }
    let child = std::process::Command::new(std::env::current_exe()?)
        .args(["all_ace_entries_survive_relocation", "--nocapture"])
        .env(REOPEN, &archive)
        .output()?;
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(
        child.status.success() && stdout.contains("verified all ACE entries"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
    Ok(())
}
