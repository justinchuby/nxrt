use super::*;

pub(in super::super) fn tiny_decoder(last_token_logits: bool) -> InferenceSession {
    tiny_decoder_with_exports(last_token_logits, false)
}

pub(super) fn tiny_decoder_with_exports(
    last_token_logits: bool,
    mtp_hidden: bool,
) -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let shape = |dims: &[Dim]| -> Shape { dims.to_vec() };

    let input_ids = graph.create_named_value(
        "input_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        shape(&[batch.into(), total.into()]),
    );
    let position_ids = graph.create_named_value(
        "position_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let past_key = graph.create_named_value(
        "past_key_values.0.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    let past_value = graph.create_named_value(
        "past_key_values.0.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }

    let cast = graph.create_value(DataType::Float32, shape(&[batch.into(), sequence.into()]));
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        cast,
        &[("to", Attribute::Int(1))],
    );
    let current_kv = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), 1.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        current_kv,
        &[("axes", Attribute::Ints(vec![1, 3]))],
    );

    let logits = if last_token_logits {
        let logits = graph.create_named_value(
            "logits",
            DataType::Float32,
            shape(&[1.into(), 1.into(), 2.into()]),
        );
        let data = [10.0f32, 20.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        insert_op(
            &mut graph,
            "Constant",
            vec![],
            logits,
            &[(
                "value",
                Attribute::Tensor(TensorData::from_raw(DataType::Float32, vec![1, 1, 2], data)),
            )],
        );
        logits
    } else {
        let logits = graph.create_named_value(
            "logits",
            DataType::Float32,
            shape(&[batch.into(), sequence.into(), 1.into()]),
        );
        insert_op(
            &mut graph,
            "Unsqueeze",
            vec![cast],
            logits,
            &[("axes", Attribute::Ints(vec![2]))],
        );
        logits
    };
    let present_key = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_key, current_kv],
        present_key,
        &[("axis", Attribute::Int(2))],
    );
    let present_value = graph.create_named_value(
        "present.0.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_value, current_kv],
        present_value,
        &[("axis", Attribute::Int(2))],
    );
    for output in [logits, present_key, present_value] {
        graph.add_output(output);
    }
    if mtp_hidden {
        let hidden = graph.create_named_value(
            super::super::verify_traces::MTP_HIDDEN_OUTPUT,
            DataType::Float32,
            shape(&[batch.into(), sequence.into(), 1.into()]),
        );
        insert_op(&mut graph, "Identity", vec![logits], hidden, &[]);
        graph.add_output(hidden);
    }
    InferenceSession::from_graph(graph).expect("build tiny decoder")
}

/// A tiny hybrid decoder mirroring `tiny_decoder` but adding a recurrent
/// linear-attention layer: layer 0 carries `conv_state`/`recurrent_state`
/// (fixed loop-carried state, threaded past→present by `Identity`), layer 1 is
/// dense GQA (`key`/`value`). All ports use the conventional
/// `past_key_values.%d.*` / `present.%d.*` names, so the loader's graph-derived
/// I/O fallback can classify them without a declared `io:` block.
pub(super) fn tiny_hybrid_decoder() -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let shape = |dims: &[Dim]| -> Shape { dims.to_vec() };

    let input_ids = graph.create_named_value(
        "input_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        shape(&[batch.into(), total.into()]),
    );
    let position_ids = graph.create_named_value(
        "position_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    // Layer 0: recurrent state ports (fixed-extent, replaced each step).
    let conv_state = graph.create_named_value(
        "past_key_values.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    let recurrent_state = graph.create_named_value(
        "past_key_values.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    // Layer 1: dense GQA KV ports (growable along seq).
    let past_key = graph.create_named_value(
        "past_key_values.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    let past_value = graph.create_named_value(
        "past_key_values.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        conv_state,
        recurrent_state,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }

    let cast = graph.create_value(DataType::Float32, shape(&[batch.into(), sequence.into()]));
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        cast,
        &[("to", Attribute::Int(1))],
    );
    let current_kv = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), 1.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        current_kv,
        &[("axes", Attribute::Ints(vec![1, 3]))],
    );

    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        shape(&[batch.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        logits,
        &[("axes", Attribute::Ints(vec![2]))],
    );

    // Recurrent state: replaced wholesale (Identity pass-through here).
    let present_conv = graph.create_named_value(
        "present.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    insert_op(&mut graph, "Identity", vec![conv_state], present_conv, &[]);
    let present_recurrent = graph.create_named_value(
        "present.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    insert_op(
        &mut graph,
        "Identity",
        vec![recurrent_state],
        present_recurrent,
        &[],
    );
    // Dense KV: appended along the sequence axis.
    let present_key = graph.create_named_value(
        "present.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_key, current_kv],
        present_key,
        &[("axis", Attribute::Int(2))],
    );
    let present_value = graph.create_named_value(
        "present.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_value, current_kv],
        present_value,
        &[("axis", Attribute::Int(2))],
    );
    for output in [
        logits,
        present_conv,
        present_recurrent,
        present_key,
        present_value,
    ] {
        graph.add_output(output);
    }
    InferenceSession::from_graph(graph).expect("build tiny hybrid decoder")
}

/// A hybrid decoder whose recurrent/conv states *mutate* every step, so a
/// speculative commit oracle can distinguish "advanced by j tokens" from
/// "advanced by k tokens".
///
/// Both loop-carried states accumulate the sum of the token ids fed to a
/// forward: `present = past_state + reduce_sum(input_ids)` (broadcast over the
/// state's feature axes at batch 1). This is a deterministic function of the
/// tokens processed, exactly the property the recurrent-state commit relies on:
/// re-running only the accepted tokens from a snapshot reproduces the accepted
/// state byte-for-byte. Layer 1 is dense GQA KV (prefix-sliced on rewind), so
/// the model exercises the mixed recurrent + attention rewind seam.
pub(super) fn mutating_hybrid_decoder() -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let shape = |dims: &[Dim]| -> Shape { dims.to_vec() };

    let input_ids = graph.create_named_value(
        "input_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        shape(&[batch.into(), total.into()]),
    );
    let position_ids = graph.create_named_value(
        "position_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let conv_state = graph.create_named_value(
        "past_key_values.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    let recurrent_state = graph.create_named_value(
        "past_key_values.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    let past_key = graph.create_named_value(
        "past_key_values.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    let past_value = graph.create_named_value(
        "past_key_values.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        conv_state,
        recurrent_state,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }

    let cast = graph.create_value(DataType::Float32, shape(&[batch.into(), sequence.into()]));
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        cast,
        &[("to", Attribute::Int(1))],
    );
    // token_sum: [1, 1] scalar-per-batch accumulator broadcast into each state.
    let token_sum = graph.create_value(DataType::Float32, shape(&[batch.into(), 1.into()]));
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![cast],
        token_sum,
        &[
            ("axes", Attribute::Ints(vec![1])),
            ("keepdims", Attribute::Int(1)),
        ],
    );
    let current_kv = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), 1.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        current_kv,
        &[("axes", Attribute::Ints(vec![1, 3]))],
    );
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        shape(&[batch.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        logits,
        &[("axes", Attribute::Ints(vec![2]))],
    );

    // Recurrent states are replaced wholesale each step by accumulating the
    // per-forward token sum (broadcast over the feature axes at batch 1).
    let present_conv = graph.create_named_value(
        "present.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    insert_op(
        &mut graph,
        "Add",
        vec![conv_state, token_sum],
        present_conv,
        &[],
    );
    let present_recurrent = graph.create_named_value(
        "present.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    insert_op(
        &mut graph,
        "Add",
        vec![recurrent_state, token_sum],
        present_recurrent,
        &[],
    );
    let present_key = graph.create_named_value(
        "present.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_key, current_kv],
        present_key,
        &[("axis", Attribute::Int(2))],
    );
    let present_value = graph.create_named_value(
        "present.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_value, current_kv],
        present_value,
        &[("axis", Attribute::Int(2))],
    );
    for output in [
        logits,
        present_conv,
        present_recurrent,
        present_key,
        present_value,
    ] {
        graph.add_output(output);
    }
    InferenceSession::from_graph(graph).expect("build mutating hybrid decoder")
}

/// Sorted `(name, bytes)` of every recurrent/conv state a session carries, for
/// byte-identity comparison in the commit oracle.
pub(super) fn recurrent_state_bytes(session: &NativeDecodeSession) -> Vec<(String, Vec<u8>)> {
    let mut names: Vec<String> = session.recurrent_past_names().into_iter().collect();
    names.sort();
    names
        .into_iter()
        .map(|name| {
            let bytes = session
                .past
                .get(&name)
                .expect("recurrent state materialized")
                .as_bytes()
                .to_vec();
            (name, bytes)
        })
        .collect()
}

/// A hybrid recurrent decoder whose `logits` DEPEND on the incoming (past)
/// recurrent state: `logits[b,s,0] = input_ids[b,s] + reduce_sum(conv_state)`.
///
/// `mutating_hybrid_decoder` proves the *state* is committed correctly, but its
/// logits are state-independent, so it cannot observe the failure mode that once
/// misled a diagnosis: an eager multi-token verify forward run from a STALE
/// (non-restored) recurrent state emits *different* logits than an m=1 greedy
/// step from the correct committed state. This fixture makes that dependence
/// observable so the regression below can assert the driver's snapshot→verify→
/// restore contract is load-bearing for the emitted logits, not only the state.
pub(crate) fn state_coupled_hybrid_decoder() -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let shape = |dims: &[Dim]| -> Shape { dims.to_vec() };

    let input_ids = graph.create_named_value(
        "input_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        shape(&[batch.into(), total.into()]),
    );
    let position_ids = graph.create_named_value(
        "position_ids",
        DataType::Int64,
        shape(&[batch.into(), sequence.into()]),
    );
    let conv_state = graph.create_named_value(
        "past_key_values.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    let recurrent_state = graph.create_named_value(
        "past_key_values.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    let past_key = graph.create_named_value(
        "past_key_values.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    let past_value = graph.create_named_value(
        "past_key_values.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), past.into(), 1.into()]),
    );
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        conv_state,
        recurrent_state,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }

    let cast = graph.create_value(DataType::Float32, shape(&[batch.into(), sequence.into()]));
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        cast,
        &[("to", Attribute::Int(1))],
    );
    // Per-forward token-sum accumulator, broadcast into each recurrent state.
    let token_sum = graph.create_value(DataType::Float32, shape(&[batch.into(), 1.into()]));
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![cast],
        token_sum,
        &[
            ("axes", Attribute::Ints(vec![1])),
            ("keepdims", Attribute::Int(1)),
        ],
    );
    // logits_base[b,s,0] = input_ids[b,s].
    let logits_base = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        logits_base,
        &[("axes", Attribute::Ints(vec![2]))],
    );
    // state_scalar[b,1,1] = reduce_sum over the PAST conv_state feature axes.
    let state_scalar = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), 1.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![conv_state],
        state_scalar,
        &[
            ("axes", Attribute::Ints(vec![1, 2])),
            ("keepdims", Attribute::Int(1)),
        ],
    );
    // logits[b,s,0] = input_ids[b,s] + reduce_sum(conv_state): a step-invariant
    // read of the loop-carried recurrent state, so a stale state is observable.
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        shape(&[batch.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Add",
        vec![logits_base, state_scalar],
        logits,
        &[],
    );

    let current_kv = graph.create_value(
        DataType::Float32,
        shape(&[batch.into(), 1.into(), sequence.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![cast],
        current_kv,
        &[("axes", Attribute::Ints(vec![1, 3]))],
    );
    // Recurrent states advance by accumulating the per-forward token sum.
    let present_conv = graph.create_named_value(
        "present.0.conv_state",
        DataType::Float32,
        shape(&[batch.into(), 4.into(), 3.into()]),
    );
    insert_op(
        &mut graph,
        "Add",
        vec![conv_state, token_sum],
        present_conv,
        &[],
    );
    let present_recurrent = graph.create_named_value(
        "present.0.recurrent_state",
        DataType::Float32,
        shape(&[batch.into(), 2.into(), 4.into(), 4.into()]),
    );
    insert_op(
        &mut graph,
        "Add",
        vec![recurrent_state, token_sum],
        present_recurrent,
        &[],
    );
    let present_key = graph.create_named_value(
        "present.1.key",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_key, current_kv],
        present_key,
        &[("axis", Attribute::Int(2))],
    );
    let present_value = graph.create_named_value(
        "present.1.value",
        DataType::Float32,
        shape(&[batch.into(), 1.into(), total.into(), 1.into()]),
    );
    insert_op(
        &mut graph,
        "Concat",
        vec![past_value, current_kv],
        present_value,
        &[("axis", Attribute::Int(2))],
    );
    for output in [
        logits,
        present_conv,
        present_recurrent,
        present_key,
        present_value,
    ] {
        graph.add_output(output);
    }
    InferenceSession::from_graph(graph).expect("build state-coupled hybrid decoder")
}

pub(in super::super) fn fixed_test_pair(
    capacity: usize,
) -> anyhow::Result<(NativeDecodeSession, NativeDecodeSession)> {
    use nxrt_memory_governor::{AllocationRegistry, LeaseLedger, MemoryLedger};
    let scope = crate::ProcessorAllocationScope::external_host(
        Arc::new(MemoryLedger::new(LeaseLedger::new_for_device(
            nxrt_memory_api::DeviceKey::HOST,
            0,
            1 << 20,
            0,
        ))),
        &AllocationRegistry::new()?,
    )?;
    let open = || -> anyhow::Result<_> {
        let mut decoder = fixed_test_decoder_with_scope(capacity, Some(scope.clone()))?;
        decoder.fixed_prefix_identity = Some([42; 32]);
        Ok(decoder)
    };
    Ok((open()?, open()?))
}

pub(super) fn fixed_test_decoder(capacity: usize) -> anyhow::Result<NativeDecodeSession> {
    fixed_test_decoder_with_scope(capacity, None)
}

pub(super) fn fixed_test_decoder_with_scope(
    capacity: usize,
    scope: Option<crate::ProcessorAllocationScope>,
) -> anyhow::Result<NativeDecodeSession> {
    use nxrt_metadata::{
        BatchLayout, DecoderStateGroup, DecoderStateInitializer, DecoderStateInitializerOrigin,
        DecoderStatePort, LiteralValue, LoopStatePair, ScalarValue, ShapeRecurrence, StateAliasing,
        StateRecovery, StateReuse, TensorContract, TensorDimension,
    };

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let batch = graph.intern_symbol("batch");
    let rows = graph.intern_symbol("rows");
    let step_shape = vec![batch.into(), rows.into()];
    let scatter_shape = vec![batch.into(), rows.into(), 1.into()];
    let state_shape = vec![batch.into(), capacity.into(), 1.into()];
    let ids = graph.create_named_value("ids", DataType::Int64, step_shape.clone());
    let positions = graph.create_named_value("positions", DataType::Int64, step_shape.clone());
    let past = graph.create_named_value("history", DataType::Float32, state_shape.clone());
    for input in [ids, positions, past] {
        graph.add_input(input);
    }
    let row = graph.create_named_value("row", DataType::Float32, step_shape);
    let updates = graph.create_named_value("updates", DataType::Float32, scatter_shape.clone());
    let indices = graph.create_named_value("indices", DataType::Int64, scatter_shape);
    let present = graph.create_named_value("updated", DataType::Float32, state_shape);
    let logits =
        graph.create_named_value("scores", DataType::Float32, vec![batch.into(), 1.into()]);
    insert_op(
        &mut graph,
        "Cast",
        vec![ids],
        row,
        &[("to", Attribute::Int(1))],
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![row],
        updates,
        &[("axes", Attribute::Ints(vec![2]))],
    );
    insert_op(
        &mut graph,
        "Unsqueeze",
        vec![positions],
        indices,
        &[("axes", Attribute::Ints(vec![2]))],
    );
    insert_op(
        &mut graph,
        "ScatterElements",
        vec![past, indices, updates],
        present,
        &[("axis", Attribute::Int(1))],
    );
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![present],
        logits,
        &[
            ("axes", Attribute::Ints(vec![1])),
            ("keepdims", Attribute::Int(0)),
        ],
    );
    graph.add_output(logits);
    graph.add_output(present);

    let contract = TensorContract {
        dtype: "float32".into(),
        shape: vec![
            TensorDimension::Symbol("batch".into()),
            TensorDimension::Fixed(capacity as i64),
            TensorDimension::Fixed(1),
        ],
        optional: false,
        batch_layout: BatchLayout::RequestAligned { axis: 0 },
        padding: Vec::new(),
    };
    let io = DecoderAbi {
        sequence_source: Some(SequenceInputKind::TokenIds),
        token_input: Some("ids".into()),
        position_ids_input: Some("positions".into()),
        logits_output: Some("scores".into()),
        state_pairs: Some(vec![LoopStatePair {
            input: "history".into(),
            output: "updated".into(),
        }]),
        state_groups: vec![DecoderStateGroup {
            name: "attention".into(),
            kind: StateKind::FullAttention,
            retention: None,
            compression: None,
            extension: None,
            sequence_axis: None,
            layout: "explicit".into(),
            aliasing: StateAliasing::Forbidden,
            update: Some(StateUpdate::Replace),
            reuse: StateReuse {
                prefix_reusable: false,
                evictable_prefix: false,
            },
            recovery: StateRecovery {
                branch_access: nxrt_metadata::BranchAccess::Allowed,
                ..Default::default()
            },
            quantization: None,
            ports: vec![DecoderStatePort {
                contract: contract.clone(),
                recurrence: ShapeRecurrence::Invariant,
                maximum_extent: None,
                initializer: Some(DecoderStateInitializer {
                    origin: DecoderStateInitializerOrigin::Literal,
                    contract,
                    value: LiteralValue::Scalar(ScalarValue::Float(0.0)),
                }),
                role: None,
                layer: Some(0),
                batch_axis: Some(0),
                input: "history".into(),
                output: "updated".into(),
            }],
        }],
        ..Default::default()
    };
    let mut decoder = NativeDecodeSession::from_session_with_cuda_options_and_io(
        session_from_graph(graph),
        NativeDecodeCudaOptions {
            metadata_max_len: Some(capacity),
            ..Default::default()
        },
        Some(&io),
        scope,
    )?;
    decoder.set_prefill_chunk_size(Some(1));
    Ok(decoder)
}
