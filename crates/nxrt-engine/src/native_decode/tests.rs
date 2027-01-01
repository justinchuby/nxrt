use super::kv_commit::KvCommitLayout;
use super::*;
use nxrt_ir::{Attribute, Graph, Node, NodeId, Shape, SymbolId, TensorData, static_shape};
#[cfg(feature = "native-cuda")]
use nxrt_metadata::LoopStatePair;
use nxrt_metadata::{
    CompressedRecordContract, CompressedRecordFormat, CompressionRatio, CompressionRecurrence,
    DecoderAbi, DecoderStateGroup, DecoderStatePort, KvOwnership, SequenceInputKind, StateAliasing,
    StateKind, StatePortRole, StateRecovery, StateUpdate,
};
use prost::Message;
use std::collections::BTreeMap;

#[cfg(feature = "native-cuda")]
fn qwen_cuda_smoke_model_dir() -> Option<std::path::PathBuf> {
    let model_dir = std::env::var_os("NXRT_QWEN_CUDA_SMOKE_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/home/justinchu/qwen2.5-0.5b-int4-onnx"));
    if !model_dir.join("model.onnx").is_file() {
        eprintln!(
            "skipping CUDA smoke; target model is not installed (set NXRT_QWEN_CUDA_SMOKE_MODEL to its directory)"
        );
        return None;
    }
    Some(model_dir)
}

#[cfg(feature = "native-cuda")]
struct EnvVarGuard {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

#[cfg(feature = "native-cuda")]
impl EnvVarGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: callers must hold `env_lock()` while this guard is live, and
        // the guard restores the value on drop before releasing that lock.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }
}

#[cfg(feature = "native-cuda")]
impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: paired with `EnvVarGuard::set`; this test-only guard restores
        // process environment before the next CUDA smoke test observes it.
        unsafe {
            if let Some(previous) = &self.previous {
                std::env::set_var(self.key, previous);
            } else {
                std::env::remove_var(self.key);
            }
        }
    }
}

fn insert_op(
    graph: &mut Graph,
    op_type: &str,
    inputs: Vec<nxrt_ir::ValueId>,
    output: nxrt_ir::ValueId,
    attributes: &[(&str, Attribute)],
) {
    let mut node = Node::new(
        NodeId(0),
        op_type,
        inputs.into_iter().map(Some).collect(),
        vec![output],
    );
    for (name, value) in attributes {
        node.attributes.insert((*name).to_string(), value.clone());
    }
    graph.insert_node(node);
}

pub(super) fn target_io(sequence_source: SequenceInputKind) -> DecoderAbi {
    DecoderAbi {
        sequence_source: Some(sequence_source),
        kv_ownership: Some(KvOwnership::Owned),
        kv_layout: None,
        token_input: (sequence_source == SequenceInputKind::TokenIds).then(|| "input_ids".into()),
        inputs_embeds_input: (sequence_source == SequenceInputKind::InputsEmbeds)
            .then(|| "embedded_sequence".into()),
        attention_mask_input: Some("attention_mask".into()),
        position_ids_input: None,
        logits_indices_input: None,
        valid_tokens_input: None,
        logits_output: Some("logits".into()),
        hidden_output: None,
        kv_inputs: Some(vec!["cache_key".into()]),
        kv_outputs: Some(vec!["next_key".into()]),
        encoder_hidden_states_input: None,
        audio_features_input: None,
        cross_kv_inputs: None,
        cross_kv_outputs: None,
        state_pairs: None,
        optional_inputs: BTreeMap::new(),
        static_cache: None,
        state_groups: Vec::new(),
        auxiliary_outputs: Vec::new(),
        aliasing: None,
    }
}

pub(super) fn tiny_decoder_io() -> DecoderAbi {
    DecoderAbi {
        sequence_source: Some(SequenceInputKind::TokenIds),
        kv_ownership: Some(KvOwnership::Owned),
        kv_layout: None,
        token_input: Some("input_ids".into()),
        inputs_embeds_input: None,
        attention_mask_input: Some("attention_mask".into()),
        position_ids_input: Some("position_ids".into()),
        logits_indices_input: None,
        valid_tokens_input: None,
        logits_output: Some("logits".into()),
        hidden_output: None,
        kv_inputs: Some(vec![
            "past_key_values.0.key".into(),
            "past_key_values.0.value".into(),
        ]),
        kv_outputs: Some(vec!["present.0.key".into(), "present.0.value".into()]),
        encoder_hidden_states_input: None,
        audio_features_input: None,
        cross_kv_inputs: None,
        cross_kv_outputs: None,
        state_pairs: None,
        optional_inputs: BTreeMap::new(),
        static_cache: None,
        state_groups: Vec::new(),
        auxiliary_outputs: Vec::new(),
        aliasing: None,
    }
}

pub(super) fn tiny_embedding_target(with_routed_input: bool) -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    let batch = graph.intern_symbol("batch");
    let sequence = graph.intern_symbol("sequence");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let embedded_sequence = graph.create_named_value(
        "embedded_sequence",
        DataType::Float32,
        vec![batch.into(), sequence.into(), 1.into()],
    );
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        vec![batch.into(), total.into()],
    );
    let routed = with_routed_input.then(|| {
        graph.create_named_value(
            "routed_features",
            DataType::Float32,
            vec![batch.into(), sequence.into(), 1.into()],
        )
    });
    let cache_key = graph.create_named_value(
        "cache_key",
        DataType::Float32,
        vec![batch.into(), 1.into(), past.into(), 1.into()],
    );
    graph.add_input(embedded_sequence);
    graph.add_input(attention_mask);
    if let Some(routed) = routed {
        graph.add_input(routed);
    }
    graph.add_input(cache_key);

    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![batch.into(), sequence.into(), 1.into()],
    );
    if let Some(routed) = routed {
        insert_op(
            &mut graph,
            "Add",
            vec![embedded_sequence, routed],
            logits,
            &[],
        );
    } else {
        insert_op(&mut graph, "Identity", vec![embedded_sequence], logits, &[]);
    }
    let next_key = graph.create_named_value(
        "next_key",
        DataType::Float32,
        vec![1.into(), 1.into(), 2.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Constant",
        vec![],
        next_key,
        &[(
            "value",
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float32,
                vec![1, 1, 2, 1],
                vec![0; 2 * std::mem::size_of::<f32>()],
            )),
        )],
    );
    for output in [logits, next_key] {
        graph.add_output(output);
    }
    session_from_graph(graph)
}

fn tiny_step_producer() -> InferenceSession {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    let input = graph.create_named_value(
        "producer_input",
        DataType::Float32,
        vec![1.into(), 2.into(), 1.into()],
    );
    let output = graph.create_named_value(
        "producer_output",
        DataType::Float32,
        vec![1.into(), 2.into(), 1.into()],
    );
    graph.add_input(input);
    insert_op(&mut graph, "Identity", vec![input], output, &[]);
    graph.add_output(output);
    session_from_graph(graph)
}

fn session_from_graph(graph: Graph) -> InferenceSession {
    let bytes = onnx_std::Model::new(graph)
        .to_proto()
        .expect("serialize ONNX model")
        .encode_to_vec();
    InferenceSession::builder()
        .model_bytes(bytes)
        .build()
        .expect("load ONNX model")
}

#[cfg(feature = "native-cuda")]
#[derive(Clone, Copy)]
enum AuxOutput {
    /// Static `[1, 1]` auxiliary output produced by `Cast(input_ids)`. The
    /// original capture-safe smoke case: no symbolic dims to reason about.
    StaticUnit,
    /// `[batch, 1]` auxiliary output whose leading dim is a *genuine*
    /// symbolic `batch` dim shared with `input_ids`. It resolves to `1` at
    /// decode, so it is structurally a decode unit and capture must still
    /// succeed with the output persistently bound (collapsed to `[1, 1]`).
    SymbolicBatch,
    /// `[1, total_seq]` auxiliary output produced by `Cast(attention_mask)`,
    /// whose trailing dim is the symbolic `total_seq` dim. That dim grows
    /// with the sequence and is NOT batch/query-seq, so F1 must decline to
    /// persistently bind it (collapsing to `[1, 1]` would under-allocate)
    /// and fall back to eager, where the executor JIT-sizes it each step.
    SymbolicTotalSeq,
    /// `[logits_rows]` auxiliary output produced by `Cast(logits_indices)`.
    /// Captured decode binds `logits_indices` to one row, so its row symbol is
    /// a decode unit and the output stays persistently bindable.
    SymbolicLogitsRows,
}

#[cfg(feature = "native-cuda")]
fn capture_safe_cuda_decoder(
    graph_capture: bool,
    max_len: usize,
) -> anyhow::Result<NativeDecodeSession> {
    build_cuda_decoder(graph_capture, max_len, AuxOutput::StaticUnit)
}

#[cfg(feature = "native-cuda")]
fn build_cuda_decoder(
    graph_capture: bool,
    max_len: usize,
    aux: AuxOutput,
) -> anyhow::Result<NativeDecodeSession> {
    build_cuda_decoder_with_fixed_state(graph_capture, Some(max_len), aux, false)
}

#[cfg(feature = "native-cuda")]
fn build_cuda_decoder_with_fixed_state(
    graph_capture: bool,
    kv_max_len: Option<usize>,
    aux: AuxOutput,
    fixed_state: bool,
) -> anyhow::Result<NativeDecodeSession> {
    use prost::Message;

    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let batch = graph.intern_symbol("batch");
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");
    let logits_rows = graph.intern_symbol("logits_rows");

    // input_ids declares a symbolic batch dim for the SymbolicBatch case so
    // the aux output can legitimately *share* it; it is bound to `[1, 1]` at
    // decode regardless, so the other cases are unaffected.
    let input_ids_shape = match aux {
        AuxOutput::SymbolicBatch => vec![batch.into(), 1.into()],
        _ => vec![1.into(), 1.into()],
    };
    let input_ids = graph.create_named_value("input_ids", DataType::Int64, input_ids_shape);
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        vec![1.into(), total.into()],
    );
    let position_ids =
        graph.create_named_value("position_ids", DataType::Int64, vec![1.into(), 1.into()]);
    let past_key = graph.create_named_value(
        "past_key_values.0.key",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    let past_value = graph.create_named_value(
        "past_key_values.0.value",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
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
    let logits_indices = matches!(aux, AuxOutput::SymbolicLogitsRows).then(|| {
        let value =
            graph.create_named_value("logits_indices", DataType::Int64, vec![logits_rows.into()]);
        graph.add_input(value);
        value
    });
    let conv_state = fixed_state.then(|| {
        let value = graph.create_named_value(
            "past_key_values.0.conv_state",
            DataType::Float16,
            vec![1.into(), 4.into(), 3.into()],
        );
        graph.add_input(value);
        value
    });

    let logits = graph.create_named_value("logits", DataType::Float32, vec![1.into(), 1.into()]);
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        logits,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let present_key = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![past_key],
        present_key,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let present_value = graph.create_named_value(
        "present.0.value",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![past_value],
        present_value,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    // Auxiliary output geometry drives the F1 structural analysis.
    let (aux_shape, aux_source): (Vec<Dim>, _) = match aux {
        AuxOutput::StaticUnit => (vec![1.into(), 1.into()], input_ids),
        AuxOutput::SymbolicBatch => (vec![batch.into(), 1.into()], input_ids),
        AuxOutput::SymbolicTotalSeq => (vec![1.into(), total.into()], attention_mask),
        AuxOutput::SymbolicLogitsRows => (
            vec![logits_rows.into()],
            logits_indices.expect("logits_indices input for SymbolicLogitsRows"),
        ),
    };
    let auxiliary = graph.create_named_value("auxiliary_state", DataType::Float32, aux_shape);
    insert_op(
        &mut graph,
        "Cast",
        vec![aux_source],
        auxiliary,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    for output in [logits, present_key, present_value, auxiliary] {
        graph.add_output(output);
    }
    if let Some(conv_state) = conv_state {
        let present_conv_state = graph.create_named_value(
            "present.0.conv_state",
            DataType::Float16,
            vec![1.into(), 4.into(), 3.into()],
        );
        insert_op(
            &mut graph,
            "Identity",
            vec![conv_state],
            present_conv_state,
            &[],
        );
        graph.add_output(present_conv_state);
    }

    let model = onnx_std::Model::new(graph).to_proto()?.encode_to_vec();
    let session = InferenceSession::builder()
        .model_bytes(model)
        .device(DevicePreference::Gpu { index: Some(0) })
        .build()
        .context("build capture-safe CUDA decoder")?;
    if fixed_state {
        let mut io = tiny_decoder_io();
        io.state_pairs = Some(vec![LoopStatePair {
            input: "past_key_values.0.conv_state".into(),
            output: "present.0.conv_state".into(),
        }]);
        NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(
            session,
            kv_max_len,
            Some(&io),
        )
    } else {
        NativeDecodeSession::from_session_with_cuda_options_and_io(
            session,
            NativeDecodeCudaOptions {
                decode_batch: None,
                kv_max_len,
                metadata_max_len: None,
                graph_capture: Some(graph_capture),
                weight_offload_enabled: None,
                weight_offload_stable_va: None,
            },
            Some(&DecoderAbi {
                logits_indices_input: logits_indices.map(|_| "logits_indices".into()),
                ..tiny_decoder_io()
            }),
            None,
        )
    }
}

/// Build the synthetic single-layer CUDA decoder with **no** KV length bound:
/// neither an explicit `kv_max_len` nor model `metadata_max_len`, so
/// `resolve_cuda_kv_capacity` returns the deliberate `usize::MAX` "unbounded
/// until growth fails" sentinel. This is the shape a model with no declared
/// `max_sequence_length` produces on the non-VMM native-CUDA decode path. We go
/// through the `fixed_state` builder purely because it declares the graph
/// decode ABI ports explicitly via `tiny_decoder_io()`; the default (non-VMM)
/// KV path is unaffected by the extra recurrent state pair, so
/// `kv_commits_on_demand` stays false and this reproduces the metadata-less
/// non-VMM construction exactly.
#[cfg(feature = "native-cuda")]
fn build_cuda_decoder_unbounded() -> anyhow::Result<NativeDecodeSession> {
    build_cuda_decoder_with_fixed_state(false, None, AuxOutput::StaticUnit, true)
}

#[cfg(feature = "native-cuda")]
fn binding_addresses(session: &NativeDecodeSession) -> Vec<usize> {
    session
        .cuda
        .as_ref()
        .expect("CUDA state")
        .bindings
        .iter()
        .map(|binding| binding.device_ptr() as usize)
        .collect()
}

/// Build a synthetic CUDA decoder with three fixed recurrent states. The first
/// state feeds `logits`, and every state accumulates the decoded token id, so
/// stale or partially restored state is observable while first/middle/last
/// restore failures can be injected independently.
#[cfg(feature = "native-cuda")]
fn build_cuda_recurrent_logits_decoder(max_len: usize) -> anyhow::Result<NativeDecodeSession> {
    use prost::Message;

    let mut graph = Graph::new();
    graph.set_opset_import("", 13);
    let total = graph.intern_symbol("total");
    let past = graph.intern_symbol("past");

    let input_ids =
        graph.create_named_value("input_ids", DataType::Int64, vec![1.into(), 1.into()]);
    let attention_mask = graph.create_named_value(
        "attention_mask",
        DataType::Int64,
        vec![1.into(), total.into()],
    );
    let position_ids =
        graph.create_named_value("position_ids", DataType::Int64, vec![1.into(), 1.into()]);
    let past_key = graph.create_named_value(
        "past_key_values.0.key",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    let past_value = graph.create_named_value(
        "past_key_values.0.value",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    let conv_states = (0..3)
        .map(|layer| {
            graph.create_named_value(
                format!("past_key_values.{layer}.conv_state"),
                DataType::Float16,
                vec![1.into(), 4.into(), 3.into()],
            )
        })
        .collect::<Vec<_>>();
    for input in [
        input_ids,
        attention_mask,
        position_ids,
        past_key,
        past_value,
    ] {
        graph.add_input(input);
    }
    for &conv_state in &conv_states {
        graph.add_input(conv_state);
    }

    // logits = ReduceSum(Cast(conv_state)) — depends on the INCOMING recurrent
    // state, so a stale (non-zeroed) conv_state changes the emitted logits. Cast
    // to f32 first: cuDNN reduction does not support Float16 inputs.
    let conv_f32 = graph.create_named_value(
        "conv_state_f32",
        DataType::Float32,
        vec![1.into(), 4.into(), 3.into()],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![conv_states[0]],
        conv_f32,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let logits = graph.create_named_value(
        "logits",
        DataType::Float32,
        vec![1.into(), 1.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "ReduceSum",
        vec![conv_f32],
        logits,
        &[("keepdims", Attribute::Int(1))],
    );

    // present.0.conv_state = conv_state + Cast(input_ids) — accumulate the token
    // id into every recurrent slot so the state grows deterministically per step.
    let token_f16 =
        graph.create_named_value("token_f16", DataType::Float16, vec![1.into(), 1.into()]);
    insert_op(
        &mut graph,
        "Cast",
        vec![input_ids],
        token_f16,
        &[("to", Attribute::Int(DataType::Float16 as i64))],
    );
    let mut present_conv_states = Vec::new();
    for (layer, &conv_state) in conv_states.iter().enumerate() {
        let present = graph.create_named_value(
            format!("present.{layer}.conv_state"),
            DataType::Float16,
            vec![1.into(), 4.into(), 3.into()],
        );
        insert_op(&mut graph, "Add", vec![conv_state, token_f16], present, &[]);
        present_conv_states.push(present);
    }

    let present_key = graph.create_named_value(
        "present.0.key",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![past_key],
        present_key,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );
    let present_value = graph.create_named_value(
        "present.0.value",
        DataType::Float32,
        vec![1.into(), 1.into(), past.into(), 1.into()],
    );
    insert_op(
        &mut graph,
        "Cast",
        vec![past_value],
        present_value,
        &[("to", Attribute::Int(DataType::Float32 as i64))],
    );

    for output in [logits, present_key, present_value] {
        graph.add_output(output);
    }
    for present in present_conv_states {
        graph.add_output(present);
    }

    let model = onnx_std::Model::new(graph).to_proto()?.encode_to_vec();
    let session = InferenceSession::builder()
        .model_bytes(model)
        .device(DevicePreference::Gpu { index: Some(0) })
        .build()
        .context("build recurrent-logits CUDA decoder")?;
    let mut io = tiny_decoder_io();
    io.state_pairs = Some(
        (0..3)
            .map(|layer| LoopStatePair {
                input: format!("past_key_values.{layer}.conv_state"),
                output: format!("present.{layer}.conv_state"),
            })
            .collect(),
    );
    NativeDecodeSession::from_session_with_cuda_kv_max_len_and_io(session, Some(max_len), Some(&io))
}

#[cfg(feature = "native-cuda")]
fn input_update_stats(session: &NativeDecodeSession) -> [DeviceBindingTransferStats; 3] {
    let state = session.cuda.as_ref().expect("CUDA state");
    [
        state.bindings[0].transfer_stats(),
        state.bindings[state.input_ids_binding].transfer_stats(),
        state.bindings[state.position_ids_binding.expect("position_ids binding")].transfer_stats(),
    ]
}

#[cfg(feature = "native-cuda")]
fn assert_single_value_uploads(
    before: [DeviceBindingTransferStats; 3],
    after: [DeviceBindingTransferStats; 3],
) {
    for (before, after) in before.into_iter().zip(after) {
        assert_eq!(after.host_upload_calls, before.host_upload_calls + 1);
        assert_eq!(
            after.host_upload_bytes,
            before.host_upload_bytes + std::mem::size_of::<i64>() as u64
        );
    }
}

#[cfg(feature = "native-cuda")]
fn assert_decode_bindings(
    session: &mut NativeDecodeSession,
    addresses: &[usize],
    token: TokenId,
    position: usize,
    max_len: usize,
) -> anyhow::Result<()> {
    assert_eq!(binding_addresses(session), addresses);
    let state = session.cuda.as_mut().expect("CUDA state");

    let input = state.bindings[state.input_ids_binding].read_bytes()?;
    assert_eq!(
        i64::from_le_bytes(input.try_into().expect("one input id")),
        i64::from(token)
    );

    let position_bytes =
        state.bindings[state.position_ids_binding.expect("position_ids binding")].read_bytes()?;
    assert_eq!(
        i64::from_le_bytes(position_bytes.try_into().expect("one position id")),
        position as i64
    );

    let mask = state.bindings[0]
        .read_bytes()?
        .chunks_exact(std::mem::size_of::<i64>())
        .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(mask.len(), max_len);
    assert!(mask[..=position].iter().all(|&value| value == 1));
    assert!(mask[position + 1..].iter().all(|&value| value == 0));
    assert_eq!(state.bindings[0].logical_shape(), &[1, position + 1]);
    for binding in &state.bindings[state.kv_binding_range.clone()] {
        assert_eq!(binding.logical_shape()[2], position + 1);
    }
    Ok(())
}

#[cfg(feature = "native-cuda")]
fn run_capture_safe_decode(
    session: &mut NativeDecodeSession,
    tokens: &[TokenId],
    addresses: &[usize],
    max_len: usize,
) -> anyhow::Result<Vec<Vec<u32>>> {
    let mut logits = Vec::with_capacity(tokens.len());
    for (position, &token) in tokens.iter().enumerate() {
        let before = input_update_stats(session);
        let step = session.decode(&[token], position)?;
        let after = input_update_stats(session);
        assert_single_value_uploads(before, after);
        assert_decode_bindings(session, addresses, token, position, max_len)?;
        logits.push(
            step.into_iter()
                .flatten()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
        );
    }
    Ok(logits)
}

/// Build a rank-4 growable KV pair consumed by a `com.microsoft::GroupQueryAttention`
/// node at its past_key/past_value slots (`inputs[3]` / `inputs[4]`) producing
/// `present.0.key` / `present.0.value` at `outputs[1]` / `outputs[2]`.
fn graph_with_gqa_consuming_past(
    past_key_name: &str,
    present_key_name: &str,
    past_val_name: &str,
    present_val_name: &str,
    add_shape_consumer: bool,
) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 11);
    graph.set_opset_import("com.microsoft", 1);
    let batch = graph.intern_symbol("batch");
    let past = graph.intern_symbol("past");
    let q = graph.create_named_value(
        "q",
        DataType::Float32,
        vec![batch.into(), 1.into(), 1.into()],
    );
    let past_key = graph.create_named_value(
        past_key_name,
        DataType::Float32,
        vec![batch.into(), 1.into(), past.into(), 1.into()],
    );
    let past_val = graph.create_named_value(
        past_val_name,
        DataType::Float32,
        vec![batch.into(), 1.into(), past.into(), 1.into()],
    );
    graph.add_input(q);
    graph.add_input(past_key);
    graph.add_input(past_val);
    let attn_out = graph.create_named_value(
        "attn_out",
        DataType::Float32,
        vec![batch.into(), 1.into(), 1.into()],
    );
    let present_key = graph.create_named_value(
        present_key_name,
        DataType::Float32,
        vec![batch.into(), 1.into(), past.into(), 1.into()],
    );
    let present_val = graph.create_named_value(
        present_val_name,
        DataType::Float32,
        vec![batch.into(), 1.into(), past.into(), 1.into()],
    );
    let mut node = nxrt_ir::Node::new(
        nxrt_ir::NodeId(0),
        "GroupQueryAttention",
        vec![Some(q), None, None, Some(past_key), Some(past_val)],
        vec![attn_out, present_key, present_val],
    );
    node.set_domain("com.microsoft");
    graph.insert_node(node);
    if add_shape_consumer {
        let shape_out = graph.create_named_value("past_shape", DataType::Int64, vec![4.into()]);
        graph.insert_node(nxrt_ir::Node::new(
            nxrt_ir::NodeId(1),
            "Shape",
            vec![Some(past_key)],
            vec![shape_out],
        ));
        graph.add_output(shape_out);
    }
    graph.add_output(present_key);
    graph.add_output(present_val);
    graph
}

/// Serializes the environment-variable-mutating tests so their `set_var`
/// calls do not race under the parallel test runner.
fn env_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

fn low_rank_carry_plan(carry_shape: &[usize], aliasing: StateAliasing) -> csa::CompressedStatePlan {
    let port = |role, input: &str, output: &str| DecoderStatePort {
        contract: Default::default(),
        recurrence: nxrt_metadata::ShapeRecurrence::Invariant,
        maximum_extent: None,
        initializer: None,
        role: Some(role),
        layer: Some(0),
        batch_axis: Some(0),
        input: input.to_string(),
        output: output.to_string(),
    };
    let compression = Some(CompressedRecordContract {
        ratio: CompressionRatio::new(128).unwrap(),
        record_format: CompressedRecordFormat::F32,
        indexed: false,
        recurrence: CompressionRecurrence::Standard,
    });
    let groups = [
        DecoderStateGroup {
            name: "records".to_string(),
            kind: StateKind::CompressedAttention,
            retention: None,
            extension: None,
            compression,
            sequence_axis: Some(2),
            layout: "batch_feature_record".to_string(),
            aliasing,
            update: Some(StateUpdate::Append),
            reuse: Default::default(),
            recovery: StateRecovery::default(),
            quantization: None,
            ports: vec![port(
                StatePortRole::CompressedKv,
                "past_record",
                "present_record",
            )],
        },
        DecoderStateGroup {
            name: "carries".to_string(),
            kind: StateKind::CompressedAttention,
            retention: None,
            extension: None,
            compression,
            sequence_axis: None,
            layout: "batch_carry".to_string(),
            aliasing,
            update: Some(StateUpdate::Replace),
            reuse: Default::default(),
            recovery: StateRecovery::default(),
            quantization: None,
            ports: vec![port(
                StatePortRole::CompressionCarry,
                "past_carry",
                "present_carry",
            )],
        },
    ];
    let meta = |name: &str, shape: &[usize]| nxrt_session::IoMeta {
        name: name.to_string(),
        dtype: DataType::Float32,
        shape: static_shape(shape.iter().copied()),
    };
    csa::resolve_compressed_state(
        &[
            meta("past_record", &[1, 1, 0]),
            meta("past_carry", carry_shape),
        ],
        &[
            meta("present_record", &[1, 1, 0]),
            meta("present_carry", carry_shape),
        ],
        &groups,
    )
    .expect("low-rank carry plan")
}

/// Fill each `(batch, head)` block of a `[1, H, capacity, Dh]` cache with a
/// value that identifies the block and row it came from, so a relocation that
/// uses the wrong stride produces recognisably wrong numbers rather than
/// plausible ones.
fn kv_probe_value(block: usize, row: usize, lane: usize) -> f32 {
    (block * 1_000_000 + row * 1_000 + lane) as f32
}

/// Allocate a `[1, heads, capacity, head_dim]` f32 KV binding whose first
/// `live` rows carry a distinct value per `(head, row, lane)`.
fn seeded_kv_binding(
    session: &InferenceSession,
    pair: &(String, String),
    heads: usize,
    capacity: usize,
    head_dim: usize,
    live: usize,
    salt: usize,
) -> DeviceIoBinding {
    let mut binding = session
        .allocate_device_binding(
            pair.1.clone(),
            Some(pair.0.clone()),
            DataType::Float32,
            vec![1, heads, capacity, head_dim],
            vec![1, heads, live, head_dim],
        )
        .expect("allocate KV binding");
    let mut seeded = vec![0f32; heads * capacity * head_dim];
    for block in 0..heads {
        for row in 0..live {
            for lane in 0..head_dim {
                seeded[block * capacity * head_dim + row * head_dim + lane] =
                    kv_probe_value(block, row, lane) + salt as f32 * 0.5;
            }
        }
    }
    let bytes: Vec<u8> = seeded.iter().flat_map(|v| v.to_le_bytes()).collect();
    binding.write_bytes(0, &bytes).expect("seed cache");
    binding
}

/// Read a binding back as f32 and assert its first `live` rows per head match
/// the seeded pattern at the binding's *current* capacity.
fn assert_kv_prefix_intact(
    binding: &mut DeviceIoBinding,
    heads: usize,
    head_dim: usize,
    live: usize,
    salt: usize,
    context: &str,
) {
    let capacity = binding.physical_shape()[2];
    let raw = binding.read_bytes().expect("read cache");
    let values: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for block in 0..heads {
        for row in 0..live {
            for lane in 0..head_dim {
                assert_eq!(
                    values[block * capacity * head_dim + row * head_dim + lane],
                    kv_probe_value(block, row, lane) + salt as f32 * 0.5,
                    "{context}: head {block} row {row} lane {lane}"
                );
            }
        }
    }
}

fn cpu_prefix_engine() -> anyhow::Result<crate::Engine> {
    crate::Engine::from_dir(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm"),
        crate::EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_decode_batch: Some(1),
            ..Default::default()
        },
    )
}

#[cfg(target_os = "macos")]
#[path = "native_plugin_arena_tests.rs"]
mod native_plugin_arena_tests;

#[path = "engine_controlflow_snapshot_tests.rs"]
mod engine_controlflow_snapshot_tests;

#[cfg(target_os = "macos")]
#[path = "native_plugin_constant_fusion_tests.rs"]
mod native_plugin_constant_fusion_tests;

#[path = "tests/generic_producer_context.rs"]
mod generic_producer_context;

#[cfg(feature = "native-cuda")]
pub(super) fn create_cuda_kernel_fixture(
    ordinal: u32,
) -> nxrt_ep_api::Result<std::sync::Arc<dyn nxrt_ep_api::ExecutionProvider>> {
    Ok(std::sync::Arc::new(
        nxrt_ep_cuda::CudaExecutionProvider::initialized(ordinal)?,
    ))
}

mod atomic_restore;
mod bootstrap;
mod checkpoint;
mod cuda_vmm;
mod indexing;
mod inline;
mod kv_growth;
mod mirror;
mod mtp;
mod outputs;
mod parameters;
mod scopes;
mod tiered;

mod decoder_fixtures;
pub(crate) use decoder_fixtures::state_coupled_hybrid_decoder;
use decoder_fixtures::*;
pub(super) use decoder_fixtures::{fixed_test_pair, tiny_decoder};

mod parameter_fixtures;
use parameter_fixtures::*;
