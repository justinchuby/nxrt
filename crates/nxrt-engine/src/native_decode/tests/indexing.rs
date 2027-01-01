use super::*;

#[test]
fn automatic_parameter_index_admits_exact_descriptors_refuses_before_allocation_and_retries() {
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    use nxrt_metadata::AdapterSourceParameterIdentity;
    let native = automatic_two_parameter_decoder(
        "second.source.weight",
        "in_out",
        DataType::Float32,
        [2., 7., 13., 17.],
        None,
    );
    let authority = MemoryLedger::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1024, 0));
    let policy = AdapterSourceParameterIdentity::ExactInitializerNames;
    let pressure = authority
        .reserve(Tier::Host, 1024, MemoryRole::Activation, HolderId::new(989))
        .unwrap();
    assert!(
        format!(
            "{:#}",
            native
                .parameter_resolver(&policy, &authority)
                .err()
                .unwrap()
        )
        .contains("admit borrowed Native parameter index")
    );
    assert_eq!(authority.used(Tier::Host), 1024);
    assert_eq!(native.current_len(), 0);
    drop(pressure);
    let resolver = native.parameter_resolver(&policy, &authority).unwrap();
    assert_eq!(
        authority.used(Tier::Host),
        2 * std::mem::size_of::<(&str, usize)>() as u64
    );
    drop(resolver);
    assert_eq!(authority.used(Tier::Host), 0);
}

#[test]
fn automatic_parameter_index_refuses_queried_ambiguous_provenance() {
    use nxrt_ir::parameter_overlay::ParameterSource;
    use nxrt_memory_api::DeviceKey;
    use nxrt_memory_governor::{LeaseLedger, MemoryLedger};
    use nxrt_metadata::{AdapterSourceParameterIdentity, AdapterSourceParameterStorage};
    let native = automatic_two_parameter_decoder(
        "模块.投影.weight",
        "in_out",
        DataType::Float32,
        [2., 7., 13., 17.],
        None,
    );
    let authority = MemoryLedger::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1024, 0));
    let policy = AdapterSourceParameterIdentity::OriginalParameterNames {
        metadata_property: "export.original.parameter".into(),
    };
    let resolver = native.parameter_resolver(&policy, &authority).unwrap();
    let source = ParameterSource::OriginalName {
        property: "export.original.parameter".into(),
        name: "模块.投影.weight".into(),
    };
    let error = resolver
        .resolve(&source, &AdapterSourceParameterStorage::InOut, 2, 2)
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("multiple factory parameters"));
    assert_eq!(native.current_len(), 0);
}

#[test]
fn automatic_sparse_adapter_references_use_actual_factor_count_and_retry_exact_host_credit()
-> anyhow::Result<()> {
    use crate::pipeline::{
        AdapterActivation, AdapterSelection, NativeAdapterPlan, NativeAdapterRuntime,
    };
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{HolderId, LeaseLedger, MemoryAuthority, MemoryLedger};
    use serde_json::json;
    let root = tempfile::tempdir()?;
    for (alias, module, a, b) in [
        ("red", "模块.投影", [1f32, 0.], [1f32, 0.]),
        ("blue", "second.source", [0f32, 1.], [0f32, 1.]),
    ] {
        let mut targets = serde_json::Map::new();
        targets.insert(format!("{module}.weight"), json!({"a":a,"b":b}));
        std::fs::write(
            root.path().join(format!("{alias}.json")),
            serde_json::to_vec(&json!({"targets":targets}))?,
        )?;
    }
    let mut artifacts = serde_json::Map::new();
    for (index, alias) in ["red", "blue"].into_iter().enumerate() {
        artifacts.insert(alias.into(), json!({"index":index,"identity":alias,"version":"1","rank":1,"alpha":1.0,"dtype":"float32","weights":[{"location":format!("{alias}.json"),"loader_capability":"onnx-genai.adapters.json@1","scale_encoding":"alpha_over_rank","format":"json"}]}));
    }
    let service = Arc::new(serde_json::from_value(json!({
        "targets":{"kind":"discover","component":"model","source_identity":{"kind":"original_parameter_names","metadata_property":"export.original.parameter"},"source_storage":{"kind":"metadata_property","metadata_property":"explicit.source.axes"}},
        "selection":{"kind":"request","max_adapters":2},"application_capability":"onnx-genai.adapters@1",
        "artifacts":artifacts
    }))?);
    let authority = std::rc::Rc::new(MemoryLedger::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        1024 * 1024,
        0,
    )));
    let plan = NativeAdapterPlan::inspect(root.path(), service, authority.as_ref(), None)?;
    let mut native = automatic_two_parameter_decoder(
        "second.source.weight",
        "in_out",
        DataType::Float32,
        [2., 7., 13., 17.],
        None,
    );
    let catalogue = plan.resolve(&native, authority.as_ref())?;
    let mut runtime = NativeAdapterRuntime::new(catalogue, authority.clone());
    let selection = AdapterSelection::default().with_row([
        AdapterActivation::new("red", 1.),
        AdapterActivation::new("blue", 1.),
    ]);
    // Warm retained JSON sources, whose cache verification needs no config staging.
    // This isolates actual reference credit from unrelated source parser peaks.
    // Each artifact supplies one of two
    // targets, so this composition needs two references, not 2 targets × 2 IDs.
    drop(
        runtime
            .bind(Some(&selection), &native)?
            .expect("real sparse source factors"),
    );
    let references = 2 * std::mem::size_of::<NativeLowRankFactors<'_>>()
        + 2 * std::mem::size_of::<(NativeParameterTarget, Vec<NativeLowRankFactors<'_>>)>();
    let pressure = authority.reserve(
        Tier::Host,
        authority
            .available(Tier::Host)
            .checked_sub(references as u64)
            .unwrap(),
        MemoryRole::Activation,
        HolderId::new(991),
    )?;
    let one_byte = authority.reserve(Tier::Host, 1, MemoryRole::Activation, HolderId::new(992))?;
    let before = authority.used(Tier::Host);
    let error = runtime
        .bind(Some(&selection), &native)
        .err()
        .expect("one byte short must refuse before packing");
    assert!(
        format!("{error:#}").contains("admit temporary Native adapter references"),
        "{error:#}"
    );
    assert_eq!(authority.used(Tier::Host), before);
    assert!(native.request_bindings.is_none());
    assert_eq!(native.current_len(), 0);
    drop(one_byte);
    let frame = runtime
        .bind(Some(&selection), &native)?
        .expect("exact reference credit retries");
    let media = native.bind_request_inputs(&static_scalar(1.))?;
    let mut scope = native.enter_request_bindings(media)?;
    let checkpoint = scope.push_parameter_bindings(frame)?;
    scope.prepare_request_conditioning()?;
    assert_eq!(scope.decode(&[3], 0)?.last().unwrap(), &[116., 328.]);
    scope.pop_parameter_bindings(checkpoint);
    scope.prepare_request_conditioning()?;
    assert_eq!(scope.decode(&[3], 0)?.last().unwrap(), &[112., 164.]);
    drop(scope);
    drop(pressure);
    drop(runtime);
    assert_eq!(authority.used(Tier::Host), 0);
    Ok(())
}

#[test]
fn native_core_fork_preserves_conditioning_and_rebuilds_changed_request_kv() -> anyhow::Result<()> {
    use crate::{
        Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, SessionPosition,
    };
    fn make_engine() -> anyhow::Result<Engine> {
        let mut engine = Engine::from_dir(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-native-engine"),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..EngineConfig::default()
            },
        )?;
        // The existing authored graph changes actual KV bytes with its explicit
        // scalar port. Inject it before any logical/physical owner exists.
        engine.native_session = Some(request_static_decoder());
        Ok(engine)
    }
    fn bind(engine: &mut Engine, value: f32) -> anyhow::Result<()> {
        let native = engine.native_session.as_mut().unwrap();
        let bindings = native.bind_request_inputs(&static_scalar(value))?;
        native.install_request_bindings(bindings)
    }
    fn request(tokens: &[u32]) -> GenerateRequest {
        let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(tokens.to_vec()));
        request.options.session_prompt_mode = crate::SessionPromptMode::Full;
        request.options.max_new_tokens = 2;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        request
    }
    let mut engine = make_engine()?;
    let source = engine.create_session()?;
    bind(&mut engine, 10.0)?;
    engine.generate_in_session(source, request(&[0]))?;
    let tokens = engine.native_sessions[&source].tokens.clone();
    let position = SessionPosition::new(tokens.len());
    let same_plan = engine.prepare_session_fork(source, position)?;
    let changed_plan = engine.prepare_session_fork(source, position)?;
    // The new request is bound when rollback restores the prior input identity.
    let native = engine.native_session.as_ref().unwrap();
    let saved = native.past.version().unwrap();
    let conditioning = native.conditioning_identity();
    let base = engine.native_session_version(source)?;
    engine
        .native_session
        .as_mut()
        .unwrap()
        .leave_request_bindings();
    bind(&mut engine, 20.0)?;
    let control = crate::GenerationControl::new();
    let cancel = control.clone();
    let control = control.with_checkpoint(move |boundary| {
        if boundary == crate::GenerationBoundary::BeforeSemanticCommit {
            assert!(cancel.cancel());
        }
        Ok(())
    });
    let error = engine
        .generate_in_session_with_control_callbacks(source, request(&tokens), control, None, None)
        .unwrap_err();
    assert!(error.is::<crate::GenerationCancelled>(), "{error:#}");
    assert_eq!(engine.native_session_version(source)?, base);
    engine
        .native_session
        .as_mut()
        .unwrap()
        .leave_request_bindings();
    let restored = engine.native_session.as_ref().unwrap();
    assert_eq!(restored.conditioning_identity(), conditioning);
    assert!(saved.matches(&restored.past));
    bind(&mut engine, 10.0)?;
    let same = engine.fork_session(same_plan)?;
    let changed = engine.fork_session(changed_plan)?;
    engine.generate_in_session(source, request(&tokens))?;
    let expected = engine.native_session.as_mut().unwrap().snapshot_past()?;
    engine.generate_in_session(same, request(&tokens))?;
    let actual = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(
        actual.conditioning_identity(),
        expected.conditioning_identity()
    );
    assert_eq!(actual.host_contents(), expected.host_contents());
    engine
        .native_session
        .as_mut()
        .unwrap()
        .leave_request_bindings();
    bind(&mut engine, 20.0)?;
    engine.generate_in_session(changed, request(&tokens))?;
    let changed_state = engine.native_session.as_mut().unwrap().snapshot_past()?;
    assert_ne!(
        changed_state.conditioning_identity(),
        expected.conditioning_identity()
    );
    assert_ne!(changed_state.host_contents(), expected.host_contents());
    let mut reference = make_engine()?;
    let reference_source = reference.create_session()?;
    bind(&mut reference, 20.0)?;
    reference.generate_in_session(reference_source, request(&tokens))?;
    let reference_state = reference.native_session.as_mut().unwrap().snapshot_past()?;
    assert_eq!(
        changed_state.host_contents(),
        reference_state.host_contents()
    );
    assert_eq!(
        changed_state.cpu_kv_snapshot(),
        reference_state.cpu_kv_snapshot()
    );
    drop(reference_state);

    // Rebuilding KV for another input is legal, but cannot authorize
    // promotion into the parent even with exactly the same token prefix.
    let base = reference.native_session_version(reference_source)?;
    let position = reference.session_position(reference_source)?;
    let plan = reference.prepare_session_fork(reference_source, position)?;
    let candidate = reference.fork_session(plan)?;
    let prefix = reference.native_sessions[&reference_source].tokens.clone();
    reference
        .native_session
        .as_mut()
        .unwrap()
        .leave_request_bindings();
    bind(&mut reference, 10.0)?;
    reference.generate_in_session(candidate, request(&prefix))?;
    let rebound = reference.checkpoint_native_session(candidate)?;
    let error = reference
        .promote_native_session_checkpoint(base, &rebound)
        .unwrap_err();
    assert!(error.to_string().contains("fork point"), "{error:#}");
    assert_eq!(reference.native_session_version(reference_source)?, base);
    Ok(())
}

#[test]
fn governed_external_file_native_loader_preserves_warm_decoder_values() -> anyhow::Result<()> {
    use nxrt_ir::WeightRef;
    let root = tempfile::tempdir()?;
    let source = tiny_decoder(false);
    let mut graph = source.graph().clone();
    let raw_logits = graph.outputs()[0];
    graph
        .value_mut(raw_logits)
        .set_name(Some("unbiased_logits".into()));
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        graph.value(raw_logits).shape().to_vec(),
    );
    let bias = graph.create_named_value("external_bias", DataType::Float32, static_shape([1]));
    graph.set_initializer(
        bias,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![1],
            2_f32.to_le_bytes().to_vec(),
        ))),
    );
    insert_op(&mut graph, "Add", vec![raw_logits, bias], logits, &[]);
    let mut outputs = graph.outputs().to_vec();
    outputs[0] = logits;
    graph.set_outputs(outputs);
    let mut model = nxrt_loader::encode_model_proto(&nxrt_loader::Model::new(&graph))?;
    let initializer = model
        .graph
        .as_mut()
        .unwrap()
        .initializer
        .iter_mut()
        .find(|tensor| tensor.name == "external_bias")
        .unwrap();
    initializer.raw_data.clear();
    initializer.data_location = 1;
    initializer.external_data = [
        ("location", "decoder.weights.bin"),
        ("offset", "64"),
        ("length", "4"),
    ]
    .into_iter()
    .map(
        |(key, value)| nxrt_loader::proto::onnx::StringStringEntryProto {
            key: key.into(),
            value: value.into(),
        },
    )
    .collect();
    let mut bytes = vec![0_u8; 64];
    bytes.extend(2_f32.to_le_bytes());
    std::fs::write(root.path().join("decoder.weights.bin"), bytes)?;
    let path = root.path().join("decoder.onnx");
    std::fs::write(&path, model.encode_to_vec())?;
    let governor = crate::engine::EngineResources::new(
        crate::ResourceLimits {
            host_ram_limit: crate::ResourceLimit::Bytes(8 << 20),
            vram_limit: crate::ResourceLimit::Bytes(1024),
            ..Default::default()
        },
        false,
        nxrt_scheduler::ModelKvConfig::known(1, 1),
        0,
    )?;
    let io = tiny_decoder_io();
    let mut decoder = NativeDecodeSession::load_with_resources(
        crate::native_model_source::NativeModelSource::File((path).to_path_buf()),
        NativeDecodeDevice::Cpu,
        NativeDecodeLoadOptions {
            onnx_load_limits: &nxrt_loader::OnnxLoadLimits::default(),
            state_scope: crate::ProcessorAllocationScope::external_host(
                Arc::new(governor.memory().clone()),
                &governor.allocation_registry(),
            )?,
            parameter_overlay_sources: &[],
            external_mapping_admission: Some(governor.mapping_admission()),
            keyed_weight_files: &[],
            cpu_resources: governor.cpu_memory_resources(Default::default()),
            #[cfg(feature = "native-cuda")]
            cuda_offload_policy: None,
            #[cfg(feature = "native-cuda")]
            cuda_memory_governor: Arc::new(governor.memory().clone()),
            #[cfg(feature = "native-cuda")]
            process_memory_manager: governor.allocation_registry(),
            io: Some(&io),
            metadata_max_len: Some(64),
            key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy::Canonical,
            decode_precision: nxrt_session::DecodePrecision::Model,
            decode_batch: Some(1),
        },
    )?;
    assert_eq!(
        decoder
            .session
            .initializer_store()
            .retained_external_mappings()
            .count(),
        1,
        "actual Native loader must retain the external model file mapping"
    );
    assert_eq!(
        decoder.decode(&[1, 2, 3], 0)?,
        LogitsBatch::from_rows(
            vec![vec![3.], vec![4.], vec![5.]]
                .into_iter()
                .map(crate::LogitsRow::from_host_row)
                .collect()
        )
    );
    assert_eq!(
        decoder.decode(&[4], 3)?,
        LogitsBatch::from_rows(
            vec![vec![6.]]
                .into_iter()
                .map(crate::LogitsRow::from_host_row)
                .collect()
        )
    );
    assert_eq!(
        decoder.decode(&[7], 4)?,
        LogitsBatch::from_rows(
            vec![vec![9.]]
                .into_iter()
                .map(crate::LogitsRow::from_host_row)
                .collect()
        )
    );
    Ok(())
}

#[test]
fn native_declared_int32_positions_keep_exact_coordinates_and_checked_bounds() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let ids = graph.create_named_value("tokens", DataType::Int64, static_shape([1, 1]));
    let positions = graph.create_named_value("coordinates", DataType::Int32, static_shape([1, 1]));
    let logits = graph.create_named_value("scores", DataType::Float32, static_shape([1, 1]));
    graph.add_input(ids);
    graph.add_input(positions);
    let position_f32 =
        graph.create_named_value("position_f32", DataType::Float32, static_shape([1, 1]));
    let token_f32 = graph.create_named_value("token_f32", DataType::Float32, static_shape([1, 1]));
    insert_op(
        &mut graph,
        "Cast",
        vec![positions],
        position_f32,
        &[("to", Attribute::Int(1))],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![ids],
        token_f32,
        &[("to", Attribute::Int(1))],
    );
    insert_op(
        &mut graph,
        "Add",
        vec![position_f32, token_f32],
        logits,
        &[],
    );
    graph.add_output(logits);
    let past_len = graph.intern_symbol("position_test_past");
    let total_len = graph.intern_symbol("position_test_total");
    let past = graph.create_named_value(
        "owned_past",
        DataType::Float32,
        vec![1.into(), 1.into(), past_len.into(), 1.into()],
    );
    graph.add_input(past);
    let current =
        graph.create_named_value("position_kv", DataType::Float32, static_shape([1, 1, 1, 1]));
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![logits],
        current,
        &[("axes", Attribute::Ints(vec![1, 2]))],
    );
    let present = graph.create_named_value(
        "owned_present",
        DataType::Float32,
        vec![1.into(), 1.into(), total_len.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past, current],
        present,
        &[("axis", Attribute::Int(2))],
    );
    graph.add_output(present);
    let io = DecoderAbi {
        token_input: Some("tokens".into()),
        position_ids_input: Some("coordinates".into()),
        logits_output: Some("scores".into()),
        kv_inputs: Some(vec!["owned_past".into()]),
        kv_outputs: Some(vec!["owned_present".into()]),
        ..Default::default()
    };
    let mut session = NativeDecodeSession::from_session_with_cuda_options_and_io(
        session_from_graph(graph),
        NativeDecodeCudaOptions::default(),
        Some(&io),
        None,
    )
    .unwrap();
    let generated = session
        .build_step_positions(i32::MAX as usize, i32::MAX as usize + 1)
        .unwrap();
    assert_eq!(generated.dtype, DataType::Int32);
    assert_eq!(generated.as_bytes(), i32::MAX.to_le_bytes());
    let error = session
        .build_step_positions(i32::MAX as usize, i32::MAX as usize + 2)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("coordinates") && error.contains("2147483648"),
        "{error}"
    );
    let routed = Tensor::from_i64(&[1, 1], &[-7]).unwrap();
    let result = session.build_routed_positions(&routed, 1).unwrap();
    assert_eq!(result.dtype, DataType::Int32);
    assert_eq!(result.as_bytes(), (-7i32).to_le_bytes());
    let bad = Tensor::from_i64(&[1, 1], &[i64::from(i32::MAX) + 1]).unwrap();
    assert!(session.build_routed_positions(&bad, 1).is_err());
    let mut malformed = Tensor::from_i64(&[1, 1], &[7]).unwrap();
    malformed.shape = vec![1, 2];
    let error = format!(
        "{:#}",
        session.build_routed_positions(&malformed, 2).unwrap_err()
    );
    assert!(
        error.contains("coordinates")
            && error.contains("Int64")
            && error.contains("[1, 2]")
            && error.contains("requires 16 logical bytes")
            && error.contains("contains 8"),
        "{error}"
    );
    let bad = Tensor::from_i64(&[1, 1], &[i64::from(i32::MAX) + 1]).unwrap();
    assert!(
        session
            .decode_with_step_inputs(&[0], 0, &[("coordinates".into(), bad)])
            .is_err()
    );
    assert_eq!(session.current_len, 0);
    let actual = session
        .decode_with_step_inputs(
            &[0],
            0,
            &[(
                "coordinates".into(),
                Tensor::from_i64(&[1, 1], &[-7]).unwrap(),
            )],
        )
        .unwrap();
    assert_eq!(actual.last().unwrap(), [-7.0]);
    assert_eq!(session.decode(&[0], 1).unwrap().last().unwrap(), [1.0]);
}
