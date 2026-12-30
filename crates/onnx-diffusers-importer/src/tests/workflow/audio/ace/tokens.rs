use super::*;
#[test]
fn ace_tokens_match_reference_embeddings_in_one_workflow() -> Result<()> {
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
    let build = |tokens| {
        if tokens {
            import_ace_step_from_tokens(
                root,
                2,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        } else {
            import_ace_step_from_embeddings(
                root,
                2,
                Limits::default(),
                WeightLimits::default(),
                dance::limits(),
                Arc::new(Admission),
            )
        }
    };
    let a = tempdir()?;
    let b = tempdir()?;
    let model = build(true)?;
    let mut full = package(a.path(), model)?;
    let mut supplied = package(b.path(), build(false)?)?;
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
    let request = || -> Result<_> {
        Ok(
            PipelineGenerateRequest::new(GenerateRequest::new(GeneratePrompt::TokenIds(vec![])))
                .with_input("noise", Tensor::from_slice_f32(&values(36), &[1, 9, 4])?)
                .with_input("steps", Tensor::from_slice_i64(&[3], &[])?),
        )
    };
    let ids = request()?
        .with_input("caption_ids", Tensor::from_slice_i64(&[0, 3, 2], &[1, 3])?)
        .with_input("lyric_ids", Tensor::from_slice_i64(&[1, 2], &[1, 2])?);
    let features = request()?
        .with_input(
            "text_hidden_states",
            Tensor::from_slice_f32(&caption, &[1, 3, 6])?,
        )
        .with_input(
            "lyric_hidden_states",
            Tensor::from_slice_f32(&values(72)[6..18], &[1, 2, 6])?,
        );
    let outputs = full.run_pipeline_outputs(ids)?;
    let actual = outputs.aggregate("audio").unwrap().to_vec_f32()?;
    let wav = full.encode_audio_output(&outputs, "audio", nxrt_engine::AudioOutputFormat::Wav)?;
    // The miniature conditioned checkpoint declares a 1 Hz sample rate.
    assert_eq!((wav.channels, wav.sample_rate_hz), (2, 1));
    assert_eq!(&wav.bytes[..4], b"RIFF");
    assert_eq!(wav.bytes.len(), 44 + actual.len() * 2);
    let expected = supplied
        .run_pipeline_outputs(features)?
        .aggregate("audio")
        .unwrap()
        .to_vec_f32()?;
    assert_eq!(actual.len(), 104);
    assert_eq!(expected.len(), actual.len());
    for (x, y) in actual.iter().zip(expected) {
        assert!((x - y).abs() < 2e-5, "{x} vs {y}");
    }
    let calls = full.component_invocations();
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
    let model = build(true)?;
    let mut trace = checked_package(&model)?;
    let wf = &mut trace.metadata.pipeline.as_mut().unwrap().workflow;
    for (value, key) in [
        ("text_hidden_states", "hidden_states"),
        ("lyric_hidden_states", "auxiliary_embeddings"),
    ] {
        use nxrt_metadata::{WorkflowEmitMode, WorkflowOutputRole, WorkflowStep};
        let mut port = wf.outputs["audio"].clone();
        port.role = WorkflowOutputRole::Tensor;
        port.media = None;
        port.stage = nxrt_metadata::schema::OutputStage::PreAdapter;
        port.contract = wf.components["text_encoder"].ports.outputs[key].clone();
        wf.outputs.insert(value.into(), port);
        wf.steps.push(WorkflowStep::Emit {
            output: value.into(),
            value: value.into(),
            when: None,
            valid_length: None,
            stream: None,
            mode: WorkflowEmitMode::Replace,
            axis: None,
        });
    }
    let tmp = tempdir()?;
    let path = tmp.path().join("bundle");
    trace.write(&path, ModelFormat::Binary, WeightExport::External)?;
    let mut traced = open_engine(&path)?;
    for last in [2, 7] {
        let out = traced.run_pipeline_outputs(
            request()?
                .with_input(
                    "caption_ids",
                    Tensor::from_slice_i64(&[0, 3, last], &[1, 3])?,
                )
                .with_input("lyric_ids", Tensor::from_slice_i64(&[1, 2], &[1, 2])?),
        )?;
        let text = out.aggregate("text_hidden_states").unwrap().to_vec_f32()?;
        assert_eq!(text.len(), 18);
        let len = if last == 2 { 18 } else { 12 };
        for (x, y) in text[..len].iter().zip(caption) {
            assert!((x - y).abs() < 2e-5, "{x} vs {y}");
        }
        assert_eq!(
            out.aggregate("lyric_hidden_states").unwrap().to_vec_f32()?,
            values(72)[6..18]
        );
    }
    Ok(())
}
