use super::*;

#[test]
fn native_kv_mirror_gate_excludes_hybrid_recurrent_decoders() {
    // #695: prefix/KV-mirror reuse restores only attention KV. A hybrid
    // recurrent decoder's unmasked conv/recurrent state is NOT reconstructed
    // from a reused prefix (only re-zeroed on a full reset), so a mirrored
    // continuation would run a fresh-zero recurrent state against a reused
    // attention prefix and silently emit wrong logits. The mirror-support gate
    // must therefore decline (forcing a full recompute) whenever recurrent
    // state is present — detected generically from graph metadata, no model
    // name. Single-shot generation never consults these gates, so it is
    // unaffected.
    let hybrid = NativeDecodeSession::from_session(tiny_hybrid_decoder())
        .expect("hybrid decoder loads via graph-derived io");
    assert!(
        hybrid.has_recurrent_state(),
        "tiny_hybrid_decoder carries conv/recurrent state"
    );
    assert!(
        !hybrid.supports_host_kv_mirror(),
        "host KV-mirror reuse must be disabled for hybrid recurrent decoders (#695)"
    );
    assert!(
        !hybrid.supports_device_kv_mirror(),
        "device KV-mirror reuse must be disabled for hybrid recurrent decoders (#695)"
    );

    // Control: a pure-dense rank-4 f32 decoder has no recurrent state, so the
    // host mirror path stays enabled — the gate fires ONLY on recurrent models.
    let dense = NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
        tiny_decoder(true),
        None,
        Some(&tiny_decoder_io()),
    )
    .expect("dense decoder loads with explicit io");
    assert!(
        !dense.has_recurrent_state(),
        "tiny_decoder is pure-dense attention KV"
    );
    assert!(
        dense.supports_host_kv_mirror(),
        "pure-dense host decoders keep KV-mirror reuse enabled"
    );
}

#[test]
fn native_decoder_auto_derive_skips_dense_ambiguous_decoder() {
    // The fallback's safety gate: a pure-dense decoder derives ZERO state pairs,
    // so auto-derive declines and the model keeps its existing shape-inference
    // path — which still fails on the ambiguous token input exactly as before.
    // This proves the fallback never over-fires on models that load today.
    let error = match NativeDecodeSession::from_session(tiny_decoder(false)) {
        Ok(_) => panic!("dense ambiguous decoder must still require explicit token_input"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("token_input"), "{error:#}");
}

#[test]
fn native_decoder_requires_explicit_ambiguous_io() {
    let error = match NativeDecodeSession::from_session(tiny_decoder(false)) {
        Ok(_) => panic!("ambiguous decoder roles must require metadata"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("token_input"), "{error:#}");
}

#[cfg(feature = "gpu-tests")]
#[test]
fn cuda_routed_embeddings_use_physical_rows_and_positions() -> anyhow::Result<()> {
    use prost::Message;

    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let rows = graph.intern_symbol("rows");
    let past = graph.intern_symbol("past");
    let total = graph.intern_symbol("total");
    let embeds = graph.create_named_value(
        "embeds",
        DataType::Float32,
        vec![1.into(), rows.into(), 1.into()],
    );
    let coordinates =
        graph.create_named_value("coordinates", DataType::Int64, vec![1.into(), rows.into()]);
    graph.add_input(embeds);
    graph.add_input(coordinates);

    let coords_f32 = graph.create_value(DataType::Float32, vec![1.into(), rows.into()]);
    insert_op(
        &mut graph,
        "Cast",
        vec![coordinates],
        coords_f32,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let axis = |graph: &mut Graph, name, value: i64| {
        let id = graph.create_named_value(name, DataType::Int64, static_shape([1]));
        graph.set_initializer(
            id,
            nxrt_ir::WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![1], value.to_le_bytes().to_vec()).into(),
            ),
        );
        id
    };
    let pos_axis = axis(&mut graph, "pos_axis", 2);
    let kv_axis = axis(&mut graph, "kv_axis", 1);
    let coords_3d = graph.create_value(DataType::Float32, vec![1.into(), rows.into(), 1.into()]);
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![coords_f32, pos_axis],
        coords_3d,
        &[],
    );
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![1.into(), rows.into(), 1.into()],
    );
    insert_op(&mut graph, "Add", vec![embeds, coords_3d], logits, &[]);
    graph.add_output(logits);
    let current = graph.create_value(
        DataType::Float32,
        vec![1.into(), 1.into(), rows.into(), 1.into()],
    );
    insert_op(&mut graph, "Unsqueeze", vec![embeds, kv_axis], current, &[]);
    let k = ["past_key_values.0.key", "past_key_values.0.value"];
    let v = ["present.0.key", "present.0.value"];
    for (old, new) in k.into_iter().zip(v) {
        let old = graph.create_named_value(
            old,
            DataType::Float32,
            vec![1.into(), 1.into(), past.into(), 1.into()],
        );
        let new = graph.create_named_value(
            new,
            DataType::Float32,
            vec![1.into(), 1.into(), total.into(), 1.into()],
        );
        graph.add_input(old);
        insert_op(
            &mut graph,
            "Concat",
            vec![old, current],
            new,
            &[("axis", Attribute::Int(2))],
        );
        graph.add_output(new);
    }
    let bytes = onnx_std::Model::new(graph).to_proto()?.encode_to_vec();
    let session = InferenceSession::builder()
        .model_bytes(bytes)
        .device(DevicePreference::Gpu { index: Some(0) })
        .build()
        .context("build routed-embeddings CUDA fixture; enable CUDA on the test device")?;
    let io = DecoderAbi {
        sequence_source: Some(nxrt_metadata::SequenceInputKind::InputsEmbeds),
        inputs_embeds_input: Some("embeds".into()),
        position_ids_input: Some("coordinates".into()),
        logits_output: Some("logits".into()),
        kv_inputs: Some(k.map(str::to_owned).to_vec()),
        kv_outputs: Some(v.map(str::to_owned).to_vec()),
        ..Default::default()
    };
    let mut decoder = NativeDecodeSession::from_session_with_cuda_options_and_io(
        session,
        NativeDecodeCudaOptions {
            kv_max_len: Some(16),
            graph_capture: Some(true),
            ..Default::default()
        },
        Some(&io),
        None,
    )?;
    let embeddings = Tensor::from_f32(&[1, 3, 1], &[1.0, 2.0, 3.0])?;
    let positions = Tensor::from_i64(&[1, 3], &[10, 7, 30])?;
    let routed = [
        ("embeds".into(), embeddings),
        ("coordinates".into(), positions),
    ];
    assert_eq!(
        decoder.decode_argmax_with_step_inputs(&[7], 0, &routed)?,
        None
    );
    decoder
        .prepare_cuda_prefill_workspace_with_step_inputs(&[7], 0, &routed)?
        .require_complete()?;
    let logits = decoder.decode_cuda(&[7], 0, &routed, false)?;
    assert_eq!(logits, vec![vec![11.0], vec![9.0], vec![33.0]]);
    assert_eq!(decoder.current_len, 3);
    decoder.reset()?;
    let mut state = NativeLoopState {
        pending_tokens: vec![7],
        device_loop_k: 0,
        lookahead: Default::default(),
        staged: None,
    };
    let bindings = std::collections::BTreeMap::from([
        ("embeds".into(), "producer.embeds".into()),
        ("coordinates".into(), "producer.coordinates".into()),
    ]);
    let values = crate::pipeline::PipelineTensors::from([
        (
            "producer.embeds".into(),
            nxrt_model_io::Value::from_slice_f32(&[1.0, 2.0, 3.0], &[1, 3, 1])?,
        ),
        (
            "producer.coordinates".into(),
            nxrt_model_io::Value::from_slice_i64(&[10, 7, 30], &[1, 3])?,
        ),
    ]);
    let mut loop_adapter = NativeLoopAdapter {
        prompt_tokens: &[7],
        session: &mut decoder,
        state: &mut state,
        resident: None,
    };
    assert!(loop_adapter.needs_workflow_inputs(&bindings, &values));
    let result = loop_adapter.next_logits_with_workflow_inputs("decoder", &bindings, &values)?;
    assert_eq!(result.as_slice(), &[33.0]);
    assert_eq!(loop_adapter.processor_prompt_tokens(), [7]);
    assert_eq!(decoder.current_len, 3);
    Ok(())
}
