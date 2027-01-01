use super::*;

#[test]
fn cpu_hybrid_exact_checkpoint_restores_conditioning_outputs_with_identity() -> anyhow::Result<()> {
    use super::super::sequence_state::{MaterializedPosition, SequenceState};

    let mut io = tiny_decoder_io();
    io.encoder_hidden_states_input = Some("explicit.conditioning".into());
    io.kv_inputs = Some(vec![
        "past_key_values.1.key".into(),
        "past_key_values.1.value".into(),
    ]);
    io.kv_outputs = Some(vec!["present.1.key".into(), "present.1.value".into()]);
    io.state_pairs = Some(
        ["conv_state", "recurrent_state"]
            .map(|state| nxrt_metadata::LoopStatePair {
                input: format!("past_key_values.0.{state}"),
                output: format!("present.0.{state}"),
            })
            .to_vec(),
    );
    let mut native = request_static_decoder_from(state_coupled_hybrid_decoder(), &io, true);
    let original = native.bind_request_inputs(&static_scalar(10.0))?;
    let other = native.bind_request_inputs(&static_scalar(20.0))?;
    let mut decoder = native.enter_request_bindings(original)?;
    decoder.decode(&[2, 3], 0)?;
    let features = decoder
        .last_conditioning
        .clone()
        .context("missing checkpoint features")?;
    let history = crate::generation_payload::TokenIds::copy_from(
        crate::ProcessorAllocationScope::standalone(64),
        &[2, 3],
        crate::ProcessorAllocationRole::History,
    )?;
    let checkpoint = SequenceState::capture(&mut decoder, history)?;
    assert!(
        checkpoint
            .restore_for_continuation(&mut decoder, MaterializedPosition(2), &[2, 3])
            .unwrap_err()
            .to_string()
            .contains("no forward inputs")
    );
    decoder.decode(&[6], 2)?;
    assert_ne!(decoder.last_conditioning.as_ref(), Some(&features));
    checkpoint.restore_for_continuation(&mut decoder, MaterializedPosition(2), &[2, 3, 4])?;
    assert_eq!(decoder.last_conditioning.as_ref(), Some(&features));
    drop(decoder);
    {
        let error = checkpoint
            .restore_for_continuation(&mut native, MaterializedPosition(2), &[2, 3, 4])
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("frozen encoder/cross source input")
        );
    }
    let mut decoder = native.enter_request_bindings(other)?;
    decoder.decode(&[7], 0)?;
    let live_features = decoder.last_conditioning.clone();
    let error = checkpoint
        .restore_for_continuation(&mut decoder, MaterializedPosition(2), &[2, 3, 4])
        .unwrap_err();
    assert!(error.to_string().contains("conditioning differs"));
    assert_eq!(decoder.current_len(), 1);
    assert_eq!(decoder.last_conditioning, live_features);
    Ok(())
}

#[test]
fn scoped_conditioned_prefix_validates_live_inputs_before_install() -> anyhow::Result<()> {
    use nxrt_memory_governor::{LeaseLedger, MemoryLedger};
    let memory = MemoryLedger::new(LeaseLedger::new(0, 1 << 20, 0));
    let domain = Some(crate::PrefixCacheScope::new([1; 32]));
    let other = Some(crate::PrefixCacheScope::new([2; 32]));
    let mut source = request_static_decoder();
    let first = source.bind_request_inputs(&static_scalar(10.))?;
    let mut writer = source.enter_request_bindings(first)?;
    writer.decode(&[2, 3], 0)?;
    let (block, _lease) = writer.export_tiered_prefix_block(domain, None, &memory)?;
    assert!(
        writer
            .export_tiered_prefix_block(None, None, &memory)
            .is_err()
    );
    drop(writer);
    assert!(!source.supports_tiered_prefix_blocks(domain));

    let mut target = request_static_decoder();
    let changed = target.bind_request_inputs(&static_scalar(20.))?;
    let matching = target.bind_request_inputs(&static_scalar(10.))?;
    let mut reader = target.enter_request_bindings(changed)?;
    reader.decode(&[5], 0)?;
    let before = reader.snapshot_past()?;
    let err = reader
        .import_tiered_prefix_block(&block, domain, None)
        .unwrap_err();
    assert!(err.to_string().contains("conditioning or scope"), "{err:#}");
    assert_eq!(reader.current_len(), 1);
    assert!(reader.snapshot_past()?.host_contents() == before.host_contents());
    drop(reader);
    let mut reader = target.enter_request_bindings(matching)?;
    assert!(
        reader
            .import_tiered_prefix_block(&block, other, None)
            .is_err()
    );
    assert_eq!(reader.current_len(), 0);
    reader.import_tiered_prefix_block(&block, domain, None)?;
    assert_eq!(reader.decode(&[4], 2)?.last().unwrap(), &[39.0]);
    Ok(())
}

#[test]
fn request_static_scope_reuses_immutable_backing_and_invalidates_conditioned_kv() {
    let mut native = request_static_decoder();
    assert!(native.supports_tiered_prefix_blocks(None));
    let first = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    let same = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    let different = native.bind_request_inputs(&static_scalar(20.0)).unwrap();
    assert_eq!(first.identity(), same.identity());
    assert_ne!(first.identity(), different.identity());
    let mut scope = native.enter_request_bindings(first).unwrap();
    assert!(!scope.supports_tiered_prefix_blocks(None));
    let address = scope.request_bindings.as_ref().unwrap().inputs[0]
        .1
        .as_bytes()
        .as_ptr();
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[13.0]);
    assert_eq!(scope.decode(&[4], 2).unwrap().last().unwrap(), &[39.0]);
    assert_eq!(
        address,
        scope.request_bindings.as_ref().unwrap().inputs[0]
            .1
            .as_bytes()
            .as_ptr()
    );
    let snapshot = scope.snapshot_past().unwrap();
    let retained = scope.finish();
    assert!(
        native
            .decode(&[5], 3)
            .unwrap_err()
            .to_string()
            .contains("scope has ended")
    );
    let mut scope = native.enter_request_bindings(retained).unwrap();
    assert_eq!(scope.current_len(), 3);
    assert_eq!(scope.decode(&[5], 3).unwrap().last().unwrap(), &[54.0]);
    drop(scope);
    let mut scope = native.enter_request_bindings(same).unwrap();
    assert_eq!(scope.current_len(), 4);
    scope.restore_past_snapshot(&snapshot).unwrap();
    assert_eq!(scope.current_len(), 3);
    drop(scope);
    let mut scope = native.enter_request_bindings(different).unwrap();
    assert_eq!(scope.current_len(), 0);
    assert!(
        scope
            .restore_past_snapshot(&snapshot)
            .unwrap_err()
            .to_string()
            .contains("conditioning differs")
    );
    assert_eq!(scope.current_len(), 0);
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[23.0]);
    drop(scope);
    let empty = native
        .bind_request_inputs(&NativeRequestInputValues::new(vec![]))
        .unwrap();
    let scope = native.enter_request_bindings(empty).unwrap();
    assert_eq!(scope.current_len(), 0);
    assert_eq!(scope.conditioning_identity(), None);
}

#[test]
fn request_static_binding_rejects_shadow_shape_dtype_and_foreign_owner_before_execution() {
    let mut native = request_static_decoder();
    let other = request_static_decoder();
    let foreign = other.bind_request_inputs(&static_scalar(1.0)).unwrap();
    assert!(
        native
            .enter_request_bindings(foreign)
            .err()
            .unwrap()
            .to_string()
            .contains("another decoder owner")
    );
    for (values, expected) in [
        (
            vec![("input_ids".into(), Tensor::from_f32(&[], &[1.0]).unwrap())],
            "cannot be overridden",
        ),
        (
            vec![(
                "explicit.conditioning".into(),
                Tensor::from_f32(&[1], &[1.0]).unwrap(),
            )],
            "rank",
        ),
        (
            vec![(
                "explicit.conditioning".into(),
                Tensor::from_i64(&[], &[1]).unwrap(),
            )],
            "dtype",
        ),
        (
            vec![
                (
                    "explicit.conditioning".into(),
                    Tensor::from_f32(&[], &[1.0]).unwrap(),
                ),
                (
                    "explicit.conditioning".into(),
                    Tensor::from_f32(&[], &[2.0]).unwrap(),
                ),
            ],
            "duplicate",
        ),
    ] {
        assert!(
            native
                .bind_request_inputs(&NativeRequestInputValues::new(values))
                .err()
                .unwrap()
                .to_string()
                .contains(expected)
        );
        assert_eq!(native.current_len(), 0);
    }
    let binding = native.bind_request_inputs(&static_scalar(1.0)).unwrap();
    let mut scope = native.enter_request_bindings(binding).unwrap();
    let duplicate = vec![(
        "explicit.conditioning".into(),
        Tensor::from_f32(&[], &[2.0]).unwrap(),
    )];
    assert!(
        scope
            .decode_with_step_inputs(&[2], 0, &duplicate)
            .unwrap_err()
            .to_string()
            .contains("both request-static and routed per-step")
    );
    assert_eq!(scope.current_len(), 0);
    assert_eq!(scope.decode(&[2], 0).unwrap().last().unwrap(), &[3.0]);
}

#[test]
fn request_static_binding_admits_before_copy_and_releases_real_host_owner_on_refusal_and_drop() {
    use nxrt_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
    use nxrt_memory_api::{DeviceKey, MemoryRole, Tier};
    use nxrt_memory_governor::{
        AllocationRegistry, HolderId, LeaseLedger, MemoryAuthority, MemoryLedger,
    };
    let ledger = LeaseLedger::new_for_device(DeviceKey::HOST, 0, 1024 * 1024, 0);
    let governor = Arc::new(MemoryLedger::new(ledger));
    let manager = AllocationRegistry::new().unwrap();
    let memory = CpuBufferMemory::governed(&manager, governor.clone()).unwrap();
    let resources = CpuMemoryResources::default()
        .with_buffer_memory(memory.clone())
        .unwrap();
    let provider = Arc::new(CpuExecutionProvider::initialized_with_resources(resources).unwrap());
    let original = request_static_decoder();
    let graph = original.session.graph().clone();
    drop(original);
    let session = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(nxrt_loader::WeightStore::new()),
        Path::new("."),
        provider,
        None,
    )
    .unwrap();
    let mut native =
        NativeDecodeSession::from_session_with_io(session, &tiny_decoder_io()).unwrap();
    let before = governor.used(Tier::Host);
    let values = static_scalar(3.0);
    let pressure = governor
        .reserve(
            Tier::Host,
            governor.available(Tier::Host),
            MemoryRole::Activation,
            HolderId::new(987),
        )
        .unwrap();
    let pressured = governor.used(Tier::Host);
    let error = native.bind_request_inputs(&values).err().unwrap();
    assert!(
        format!("{error:#}")
            .contains("admit immutable request-static Native input 'explicit.conditioning'")
    );
    assert_eq!(
        governor.used(Tier::Host),
        pressured,
        "a rejected copy retained no grant/backing"
    );
    assert_eq!(native.current_len(), 0);
    assert_eq!(native.conditioning_identity(), None);
    drop(pressure);
    assert_eq!(governor.used(Tier::Host), before);
    let binding = native.bind_request_inputs(&values).unwrap();
    assert!(
        governor.used(Tier::Host) > before,
        "immutable request copy must retain actual Host funding"
    );
    let scope = native.enter_request_bindings(binding).unwrap();
    drop(scope);
    assert_eq!(
        governor.used(Tier::Host),
        before + 4,
        "successful request backing remains funded while idle"
    );
    assert_eq!(manager.process_used(Tier::Host), before + 4);
    assert_eq!(memory.retained_bytes(), 4);
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), 4);
    assert_eq!(governor.used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), before);
    let retry = native.bind_request_inputs(&values).unwrap();
    assert!(governor.used(Tier::Host) > before);
    drop(retry);
    assert_eq!(governor.used(Tier::Host), before + 4);
    assert_eq!(manager.process_used(Tier::Host), before + 4);
    assert_eq!(memory.retained_bytes(), 4);
    assert_eq!(memory.trim_idle(u64::MAX).unwrap(), 4);
    assert_eq!(governor.used(Tier::Host), before);
    assert_eq!(manager.process_used(Tier::Host), before);
}

#[test]
fn request_static_pipeline_value_owner_is_frozen_once_and_survives_source_drop() {
    let mut native = request_static_decoder();
    let values = NativeRequestInputValues::from_pipeline_values(HashMap::from([(
        "explicit.conditioning".into(),
        nxrt_model_io::Value::from_slice_f32(&[10.0], &[]).unwrap(),
    )]))
    .unwrap();
    let binding = native.bind_request_inputs(&values).unwrap();
    let tensor_binding = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    assert_eq!(
        binding.identity(),
        tensor_binding.identity(),
        "identity comes from actual frozen names/dtype/shape/bytes, not the source owner address or wrapper kind"
    );
    drop(values);
    let mut scope = native.enter_request_bindings(binding).unwrap();
    let pointer = scope.request_bindings.as_ref().unwrap().inputs[0]
        .1
        .as_bytes()
        .as_ptr();
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[13.0]);
    assert_eq!(scope.decode(&[4], 2).unwrap().last().unwrap(), &[39.0]);
    assert_eq!(
        pointer,
        scope.request_bindings.as_ref().unwrap().inputs[0]
            .1
            .as_bytes()
            .as_ptr()
    );
}

#[test]
fn request_static_optional_defaults_are_resolved_once_and_restore_after_override() {
    let original = request_static_decoder();
    let mut graph = original.session.graph().clone();
    drop(original);
    let input = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("explicit.conditioning"))
        .unwrap();
    graph.set_initializer(
        input,
        nxrt_ir::WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            vec![],
            0_f32.to_le_bytes().to_vec(),
        ))),
    );
    let mut native = NativeDecodeSession::from_session_with_io(
        InferenceSession::from_graph(graph).unwrap(),
        &tiny_decoder_io(),
    )
    .unwrap();
    assert!(
        native
            .step_inputs
            .iter()
            .find(|input| input.name == "explicit.conditioning")
            .unwrap()
            .has_default
    );
    assert_eq!(native.decode(&[2, 3], 0).unwrap().last().unwrap(), &[3.0]);
    let bindings = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    let mut scope = native.enter_request_bindings(bindings).unwrap();
    assert_eq!(scope.current_len(), 0);
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[13.0]);
    drop(scope);
    let empty = native
        .bind_request_inputs(&NativeRequestInputValues::new(vec![]))
        .unwrap();
    let mut scope = native.enter_request_bindings(empty).unwrap();
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[3.0]);
    assert_eq!(scope.decode(&[4], 2).unwrap().last().unwrap(), &[9.0]);
}

#[test]
fn request_static_full_snapshots_restore_context_outside_a_scope_and_refuse_active_mismatch() {
    let mut native = request_static_default_decoder();
    assert_eq!(native.decode(&[2, 3], 0).unwrap().last().unwrap(), &[3.0]);
    let unconditioned = native.snapshot_past().unwrap();
    let ten = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    let mut scope = native.enter_request_bindings(ten).unwrap();
    assert_eq!(scope.decode(&[2, 3], 0).unwrap().last().unwrap(), &[13.0]);
    let conditioned = scope.snapshot_past().unwrap();
    drop(scope);
    let twenty = native.bind_request_inputs(&static_scalar(20.0)).unwrap();
    let mut scope = native.enter_request_bindings(twenty).unwrap();
    scope.decode(&[4, 5], 0).unwrap();
    let before = scope.snapshot_past().unwrap().host_contents();
    assert!(
        scope
            .restore_past_snapshot(&conditioned)
            .unwrap_err()
            .to_string()
            .contains("conditioning differs")
    );
    assert_eq!(scope.snapshot_past().unwrap().host_contents(), before);
    drop(scope);
    // Full state includes all KV and its identity; no currently bound input is
    // contradicted. Re-entering the matching scope can safely reuse this prefix.
    native.restore_owned_past_snapshot(conditioned).unwrap();
    let ten = native.bind_request_inputs(&static_scalar(10.0)).unwrap();
    let mut scope = native.enter_request_bindings(ten).unwrap();
    assert_eq!(scope.current_len(), 2);
    assert_eq!(scope.decode(&[4], 2).unwrap().last().unwrap(), &[39.0]);
    drop(scope);
    // This is also the required unconditioned slot/file restore transition.
    native.restore_owned_past_snapshot(unconditioned).unwrap();
    assert_eq!(native.conditioning_identity(), None);
    assert_eq!(native.current_len(), 2);
    assert_eq!(native.decode(&[4], 2).unwrap().last().unwrap(), &[9.0]);
}

#[test]
fn request_static_recurrent_snapshots_refuse_mixed_conditioning_before_writes() {
    let mut graph = mutating_hybrid_decoder().graph().clone();
    let token = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("input_ids"))
        .unwrap();
    let cast_node = graph
        .nodes()
        .iter()
        .find(|(_, node)| node.op_type == "Cast" && node.inputs().first() == Some(&Some(token)))
        .map(|(id, _)| id)
        .unwrap();
    let cast = graph.node(cast_node).outputs()[0].unwrap();
    let raw = graph.create_value(DataType::Float32, graph.value(cast).shape().to_vec());
    let mut node = graph.node(cast_node).clone();
    node.set_output(0, Some(raw));
    graph.replace_node(cast_node, node);
    let conditioning =
        graph.create_named_value("explicit.conditioning", DataType::Float32, static_shape([]));
    graph.add_input(conditioning);
    insert_op(&mut graph, "Add", vec![raw, conditioning], cast, &[]);
    let mut io = tiny_decoder_io();
    io.kv_inputs = Some(vec![
        "past_key_values.1.key".into(),
        "past_key_values.1.value".into(),
    ]);
    io.kv_outputs = Some(vec!["present.1.key".into(), "present.1.value".into()]);
    io.state_pairs = Some(
        ["conv_state", "recurrent_state"]
            .into_iter()
            .map(|state| nxrt_metadata::LoopStatePair {
                input: format!("past_key_values.0.{state}"),
                output: format!("present.0.{state}"),
            })
            .collect(),
    );
    let mut native = NativeDecodeSession::from_session_with_io(
        InferenceSession::from_graph(graph).unwrap(),
        &io,
    )
    .unwrap();
    // One live map, two retained boundaries, and their staged restore/forward
    // copies coexist in these request-conditioning fixtures.
    let state_scope = native.fixture_state_scope(6).unwrap();
    native.bind_semantic_payload_scope(state_scope).unwrap();
    let first = native.bind_request_inputs(&static_scalar(1.0)).unwrap();
    let mut scope = native.enter_request_bindings(first).unwrap();
    scope.decode(&[1, 2], 0).unwrap();
    let old_state = recurrent_state_bytes(&scope);
    let snapshot = scope.snapshot_recurrent_state_public().unwrap();
    drop(scope);
    let second = native.bind_request_inputs(&static_scalar(2.0)).unwrap();
    let mut scope = native.enter_request_bindings(second).unwrap();
    scope.decode(&[4, 5], 0).unwrap();
    assert_ne!(
        recurrent_state_bytes(&scope),
        old_state,
        "fixture must distinguish the old and new actual carry payloads"
    );
    let before = scope.snapshot_past().unwrap().host_contents();
    for operation in 0..3 {
        let error = match operation {
            0 => scope.restore_recurrent_state_public(&snapshot),
            1 => scope.restore_state_snapshot_at(&snapshot.0, 2),
            _ => scope.rollback_recurrent_to_accepted(&snapshot, 2, &[6]),
        }
        .unwrap_err();
        assert!(
            error.to_string().contains("conditioning differs"),
            "{error:#}"
        );
        assert_eq!(scope.current_len(), 2);
        assert_eq!(
            scope.snapshot_past().unwrap().host_contents(),
            before,
            "rejected partial restore must not alter any recurrent or dense KV bytes"
        );
    }
}

#[test]
fn automatic_parameter_factors_execute_both_square_storage_axes_and_restore_media_frame() {
    use nxrt_metadata::AdapterSourceParameterStorage;
    for (axes, dtype) in ["in_out", "out_in"].into_iter().flat_map(|axes| {
        [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float64,
        ]
        .into_iter()
        .map(move |dtype| (axes, dtype))
    }) {
        let mut native = automatic_parameter_decoder(axes, dtype, [2., 7., 13., 17.], None);
        let media = native.bind_request_inputs(&static_scalar(1.)).unwrap();
        let media_identity = media.identity();
        let mut scope = native.enter_request_bindings(media).unwrap();
        let original_backing = scope.request_bindings.as_ref().unwrap().inputs[0]
            .1
            .as_bytes()
            .as_ptr();
        let target = scope
            .resolve_parameter_target(
                "opaque.saved.matrix",
                &AdapterSourceParameterStorage::MetadataProperty {
                    metadata_property: "explicit.source.axes".into(),
                },
                2,
                2,
            )
            .unwrap();
        let a = [3., 4.];
        let b = [5., 11.];
        let factors = scope
            .bind_parameter_factors(&[(
                target.clone(),
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &a,
                    b: &b,
                    scale: 1.,
                }],
            )])
            .unwrap()
            .unwrap();
        let combined_identity = factors.identity();
        let checkpoint = scope.push_parameter_bindings(factors).unwrap();
        assert_eq!(
            scope
                .request_bindings
                .as_ref()
                .unwrap()
                .inputs
                .iter()
                .find(|(name, _)| name == "explicit.conditioning")
                .unwrap()
                .1
                .as_bytes()
                .as_ptr(),
            original_backing,
            "composing factors must retain the admitted media backing"
        );
        scope.prepare_request_conditioning().unwrap();
        let combined = scope.conditioning_identity();
        assert_ne!(combined, media_identity);
        assert_ne!(
            combined, combined_identity,
            "conditioning includes both media and private factor bytes"
        );
        assert_eq!(
            scope.decode(&[3], 0).unwrap().last().unwrap(),
            &[332., 648.],
            "axes={axes}"
        );
        scope.pop_parameter_bindings(checkpoint);
        assert_eq!(
            scope.request_bindings.as_ref().unwrap().identity(),
            media_identity
        );
        scope.prepare_request_conditioning().unwrap();
        assert_eq!(
            scope.decode(&[3], 0).unwrap().last().unwrap(),
            &[112., 164.],
            "axes={axes}"
        );
        let factors = scope
            .bind_parameter_factors(&[(
                target,
                vec![NativeLowRankFactors {
                    rank: 1,
                    a: &a,
                    b: &b,
                    scale: -0.5,
                }],
            )])
            .unwrap()
            .unwrap();
        let checkpoint = scope.push_parameter_bindings(factors).unwrap();
        scope.prepare_request_conditioning().unwrap();
        assert_eq!(
            scope.decode(&[3], 0).unwrap().last().unwrap(),
            &[2., -78.],
            "axes={axes},dtype={dtype:?}"
        );
        scope.pop_parameter_bindings(checkpoint);
    }
}
