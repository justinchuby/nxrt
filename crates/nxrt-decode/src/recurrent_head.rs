//! Backend-neutral Multi-Token Prediction head state and explicit execution adapters.
//!
//! An MTP head is a small decoder module distinct from the target model. It
//! consumes a hidden state plus an embedded token and produces the next hidden
//! state (`mtp_hidden`).
//!
//! The MTP head graph exposes no `logits` output and no embedding/LM-head
//! weights. [`ProposalSession`] owns only one head forward pass plus its KV
//! buffer state and rewind cursor. The engine owns embedding, LM-head
//! projection, token selection, and the multi-step proposal loop.

//! ## Head I/O (fixture `tests/fixtures/tiny-qwen35-mtp/`)
//!
//! Inputs:
//! - `inputs_embeds`         `f32 [B, T, H]`  — embedding of the previous token
//! - `hidden_states`         `f32 [B, T, H]`  — target/prev-step hidden state
//! - `attention_mask`        `i64 [B, P+T]`
//! - `position_ids`          `i64 [B, T]`
//! - `past_key_values.0.key` `f32 [B, KVH, P, D]`
//! - `past_key_values.0.value` `f32 [B, KVH, P, D]`
//!
//! Outputs:
//! - `mtp_hidden`            `f32 [B, T, H]`
//! - `present.0.key`         `f32 [B, KVH, P+T, D]`
//! - `present.0.value`       `f32 [B, KVH, P+T, D]`

#![allow(clippy::arc_with_non_send_sync)]
// Values may carry executor-owned handles. These Arcs provide shared ownership inside
// one decode session; they are not used to move Values across threads.

use crate::ProposalSession;
use std::collections::HashMap;
use std::sync::Arc;

#[cfg(test)]
use nxrt_metadata::ProposalCacheMode;
use nxrt_mobius::proposal::mtp::MtpDecodeOptions;
use nxrt_mobius::proposal::mtp::{MtpHeadSignature, MtpIo, detect_mtp_head};
#[cfg(test)]
use nxrt_model_io::{DataType, GraphIo, TensorInfo};
use nxrt_model_io::{ModelIoError, Result, Value, interop::ProposerGraphExecution};

/// Outputs from one MTP sidecar step.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpStepOutput {
    /// Collapsed `[B,S,H]` state consumed by the shared target LM head.
    pub hidden: Vec<f32>,
    /// Recurrent `[B,S,C,H]` HC state, flattened in row-major order.
    pub state: Vec<f32>,
}

/// Admitted recurrent conditioning and projection bindings.
pub struct RecurrentHead {
    signature: MtpHeadSignature,
    io: MtpIo,
    hc_mult: usize,
}

impl<'a> ProposalSession<'a, RecurrentHead> {
    /// Admit a backend executor against the same metadata/KV/state contract.
    pub fn from_executor(
        session: Box<dyn ProposerGraphExecution + 'a>,
        options: MtpDecodeOptions,
    ) -> Result<Self> {
        Self::from_executor_with_state_bindings(session, options, &[])
    }

    /// Declared separately owned full-state ports take precedence over legacy
    /// append-KV naming. The caller must retain and supply every such input and
    /// capture its corresponding output in one complete transactional owner.
    /// No indexed cursor or valid length is inferred from this runner's count.
    pub fn from_executor_with_state_bindings(
        session: Box<dyn ProposerGraphExecution + 'a>,
        options: MtpDecodeOptions,
        state_bindings: &[(String, String)],
    ) -> Result<Self> {
        for (index, (input, output)) in state_bindings.iter().enumerate() {
            if !session.inputs().iter().any(|port| &port.name == input)
                || !session.outputs().iter().any(|port| &port.name == output)
                || state_bindings[..index]
                    .iter()
                    .any(|(old_input, old_output)| old_input == input || old_output == output)
                || input == &options.embedding_input
                || input == &options.hidden_input
                || output == &options.hidden_output
                || options.state_output.as_ref() == Some(output)
            {
                return Err(ModelIoError::InvalidArgument(format!(
                    "MTP separate state binding '{input}' -> '{output}' is missing, duplicated or shadows an invocation/carry port; provide the exact loaded state owner"
                )));
            }
        }
        if options.hc_mult == 0 {
            return Err(ModelIoError::InvalidArgument(
                "MTP hc_mult must be greater than zero".into(),
            ));
        }
        let (signature, kv_pairs, io) = detect_mtp_head(
            session.as_ref(),
            &options.embedding_input,
            &options.hidden_input,
            &options.hidden_output,
            options.state_output.as_deref(),
            state_bindings,
        ).map_err(|e| ModelIoError::InvalidArgument(e.to_string()))?
        .ok_or_else(|| {
            ModelIoError::InvalidArgument(format!(
                "MTP graph must declare embedding input '{}', hidden input '{}', and hidden output '{}'; check speculative.proposal_execution port bindings",
                options.embedding_input, options.hidden_input, options.hidden_output
            ))
        })?;
        if !state_bindings.is_empty() && io.mask_input.is_some() {
            return Err(ModelIoError::InvalidArgument(
                "MTP separately owned indexed state cannot use the legacy forward-count attention_mask builder; derive its mask inside the graph from the declared logical-length input, or provide a complete indexed-mask binding capability".into(),
            ));
        }
        if options.hidden_state_rank4 && io.hidden_rank != 4 {
            return Err(ModelIoError::InvalidArgument(format!(
                "MTP hidden_states input must be rank 4 for BSHC, got rank {}",
                io.hidden_rank
            )));
        }
        if !options.hidden_state_rank4 && io.hidden_rank != 3 {
            return Err(ModelIoError::InvalidArgument(format!(
                "legacy MTP hidden_states input must be rank 3, got rank {}",
                io.hidden_rank
            )));
        }
        Ok(Self::bind(
            session,
            RecurrentHead {
                signature,
                io,
                hc_mult: options.hc_mult,
            },
            options.kv_mode,
            options.batch_size,
            kv_pairs,
        ))
    }

    /// Inputs materialized from each actual MTP invocation. This does not
    /// include recurrent cache/fixed cells: their owners must be admitted
    /// separately against the loaded input/output inventory.
    pub fn supplies_invocation_input(&self, input: &str) -> bool {
        input == self.head.io.embeds_input
            || input == self.head.io.hidden_input
            || self.head.io.mask_input.as_deref() == Some(input)
            || self.head.io.position_input.as_deref() == Some(input)
    }

    /// Conditioning geometry from the declared MTP layout and actual forward
    /// request. This is shared by execution and explicit conditioning cells.
    pub fn conditioning_shape(&self, sequence_len: usize) -> Result<Vec<i64>> {
        let sequence = i64::try_from(sequence_len).map_err(|_| {
            ModelIoError::InvalidArgument(
                "MTP conditioning sequence exceeds signed dimensions".into(),
            )
        })?;
        let hidden = i64::try_from(self.head.signature.hidden_size).map_err(|_| {
            ModelIoError::InvalidArgument("MTP hidden width exceeds signed dimensions".into())
        })?;
        let lanes = i64::try_from(self.head.hc_mult).map_err(|_| {
            ModelIoError::InvalidArgument(
                "MTP conditioning lane count exceeds signed dimensions".into(),
            )
        })?;
        if sequence <= 0 || self.batch_size <= 0 {
            return Err(ModelIoError::InvalidArgument("MTP conditioning requires positive actual batch/sequence rows; supply a nonempty head input".into()));
        }
        Ok(if self.head.io.hidden_rank == 4 {
            vec![self.batch_size, sequence, lanes, hidden]
        } else {
            vec![self.batch_size, sequence, hidden]
        })
    }

    /// The introspected head signature.
    pub fn signature(&self) -> &MtpHeadSignature {
        &self.head.signature
    }

    /// Number of Hyper-Connection lanes bound in `hidden_states`.
    pub fn hc_mult(&self) -> usize {
        self.head.hc_mult
    }

    /// Temporary host storage needed by a valid declared head forward. Callers
    /// must keep this admission alive until returned hidden/state vectors drop
    /// or their backing is moved into another payload owner. Retained cache-map
    /// metadata uses ordinary ownership; tensors keep their original allocator owners.
    pub fn host_workspace_bytes(&self, sequence_len: usize) -> Result<u64> {
        let fail = || {
            ModelIoError::InvalidArgument("MTP host workspace overflows or has invalid batch/sequence geometry; reduce the declared dimensions/cache or use a nonempty forward".into())
        };
        let batch = usize::try_from(self.batch_size)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(fail)?;
        if sequence_len == 0 {
            return Err(fail());
        }
        let rows = batch.checked_mul(sequence_len).ok_or_else(fail)?;
        let embeds = rows
            .checked_mul(self.head.signature.hidden_size)
            .ok_or_else(fail)?;
        let hidden = embeds.checked_mul(self.head.hc_mult).ok_or_else(fail)?;
        let activation = embeds
            .checked_add(hidden)
            .and_then(|n| n.checked_mul(self.head.signature.activation_dtype.byte_size()))
            .ok_or_else(fail)?;
        let outputs = embeds
            .checked_add(hidden)
            .and_then(|n| n.checked_mul(2 * std::mem::size_of::<f32>()))
            .ok_or_else(fail)?;
        let mask = if self.head.io.mask_input.is_some() {
            self.past_len()
                .checked_add(sequence_len)
                .and_then(|n| n.checked_mul(batch))
                .ok_or_else(fail)?
        } else {
            0
        };
        let positions = if self.head.io.position_input.is_some() {
            rows
        } else {
            0
        };
        let integer_peak = mask.checked_mul(2).ok_or_else(fail)?.max(
            mask.checked_add(positions.checked_mul(2).ok_or_else(fail)?)
                .ok_or_else(fail)?,
        );
        let integers = integer_peak
            .checked_mul(std::mem::size_of::<i64>())
            .ok_or_else(fail)?;
        let ports = self
            .kv_pairs
            .len()
            .checked_add(
                2 + usize::from(self.head.io.mask_input.is_some())
                    + usize::from(self.head.io.position_input.is_some()),
            )
            .ok_or_else(fail)?;
        let input_descriptors = ports
            .checked_mul(2)
            .and_then(|n| n.checked_mul(std::mem::size_of::<(&str, &Value)>()))
            .ok_or_else(fail)?;
        let mut temporary_values = (3usize
            + 2 * if self.head.io.hidden_rank == 4 { 4 } else { 3 }
            + 2 * usize::from(self.head.io.mask_input.is_some())
            + 2 * usize::from(self.head.io.position_input.is_some()))
        .checked_mul(std::mem::size_of::<i64>())
        .ok_or_else(fail)?;
        for pair in &self.kv_pairs {
            temporary_values = temporary_values
                .checked_add(std::mem::size_of::<(String, Arc<Value>)>())
                .and_then(|n| n.checked_add(pair.past.len()))
                .and_then(|n| {
                    n.checked_add(std::mem::size_of::<Value>() + 2 * std::mem::size_of::<usize>())
                })
                .and_then(|n| {
                    n.checked_add(
                        pair.input
                            .shape
                            .len()
                            .checked_mul(std::mem::size_of::<i64>())?,
                    )
                })
                .ok_or_else(fail)?;
        }
        temporary_values = temporary_values
            .checked_add(
                self.session
                    .outputs()
                    .len()
                    .checked_mul(2)
                    .and_then(|n| n.checked_mul(std::mem::size_of::<Value>()))
                    .ok_or_else(fail)?,
            )
            .ok_or_else(fail)?;
        for output in self.session.outputs() {
            if !self.kv_pairs.iter().any(|pair| pair.present == output.name) {
                temporary_values = temporary_values
                    .checked_add(
                        output
                            .shape
                            .len()
                            .checked_mul(std::mem::size_of::<i64>())
                            .ok_or_else(fail)?,
                    )
                    .ok_or_else(fail)?;
            }
        }
        let pairs = self
            .kv_pairs
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .and_then(usize::checked_next_power_of_two)
            .ok_or_else(fail)?;
        let lookup = pairs
            .checked_mul(std::mem::size_of::<(&str, &str)>() + std::mem::size_of::<usize>())
            .and_then(|n| n.checked_add(std::mem::size_of::<HashMap<&str, &str>>()))
            .ok_or_else(fail)?;
        let bytes = activation
            .checked_add(outputs)
            .and_then(|n| n.checked_add(integers))
            .and_then(|n| n.checked_add(input_descriptors))
            .and_then(|n| n.checked_add(temporary_values))
            .and_then(|n| n.checked_add(lookup))
            .ok_or_else(fail)?;
        u64::try_from(bytes).map_err(|_| fail())
    }

    /// Run one legacy MTP-head forward and return `mtp_hidden`.
    ///
    /// Use [`Self::step_with_state`] when the sidecar exposes recurrent
    /// Hyper-Connection state.
    pub fn step(
        &mut self,
        inputs_embeds: &[f32],
        hidden_states: &[f32],
        position_start: i64,
    ) -> Result<Vec<f32>> {
        Ok(self
            .step_with_state(inputs_embeds, hidden_states, position_start)?
            .hidden)
    }

    /// Run one MTP-head forward and return collapsed hidden plus recurrent state.
    ///
    /// `inputs_embeds` and `hidden_states` are row-major `[1, seq_len, H]`.
    /// `position_start` is the position id of the first token in the step.
    pub fn step_with_state(
        &mut self,
        inputs_embeds: &[f32],
        hidden_states: &[f32],
        position_start: i64,
    ) -> Result<MtpStepOutput> {
        self.step_with_recurrence(inputs_embeds, hidden_states, position_start, &[], |_, _| {
            Ok(())
        })
    }

    /// Execute explicitly bound non-KV recurrent cells alongside the head's
    /// declared embedding/conditioning/cache ports. The caller captures outputs
    /// into its actual funded owner before this call returns, and must retain
    /// complete kernel/private undo if execution or capture fails.
    pub fn step_with_recurrence(
        &mut self,
        inputs_embeds: &[f32],
        hidden_states: &[f32],
        position_start: i64,
        cells: &[(&str, &Value)],
        mut capture: impl for<'view> FnMut(&str, crate::ProposalTensorView<'view>) -> Result<()>,
    ) -> Result<MtpStepOutput> {
        let hidden = self.head.signature.hidden_size;
        if inputs_embeds.is_empty() || !inputs_embeds.len().is_multiple_of(hidden) {
            return Err(ModelIoError::InvalidArgument(format!(
                "inputs_embeds length {} must be a non-zero multiple of hidden {hidden}",
                inputs_embeds.len()
            )));
        }
        let expected_state_len = inputs_embeds
            .len()
            .checked_mul(self.head.hc_mult)
            .ok_or_else(|| {
                ModelIoError::InvalidArgument("MTP hidden state length overflow".into())
            })?;
        if hidden_states.len() != expected_state_len {
            return Err(ModelIoError::InvalidArgument(format!(
                "hidden_states length {} must equal inputs_embeds length {} * hc_mult {}",
                hidden_states.len(),
                inputs_embeds.len(),
                self.head.hc_mult
            )));
        }
        let seq_len = inputs_embeds.len() / hidden;
        let seq_i64 = i64::try_from(seq_len)
            .map_err(|_| ModelIoError::InvalidArgument("seq_len exceeds i64".into()))?;

        let embeds = Value::from_f32_slice_as(
            inputs_embeds,
            &[self.batch_size, seq_i64, hidden as i64],
            self.head.signature.activation_dtype,
        )?;
        let hidden_shape = self.conditioning_shape(seq_len)?;
        let hidden_value = Value::from_f32_slice_as(
            hidden_states,
            &hidden_shape,
            self.head.signature.activation_dtype,
        )?;

        let step = self.step_inputs(
            seq_len,
            position_start,
            self.head.io.mask_input.as_deref(),
            self.head.io.position_input.as_deref(),
        )?;
        let mut inputs = vec![
            (self.head.io.embeds_input.as_str(), &embeds),
            (self.head.io.hidden_input.as_str(), &hidden_value),
        ];
        step.extend(&mut inputs);
        for &(name, value) in cells {
            if inputs.iter().any(|(bound, _)| *bound == name) {
                return Err(ModelIoError::InvalidArgument(format!(
                    "MTP recurrent input '{name}' shadows a reserved embedding/conditioning/KV binding; declare one unambiguous state owner"
                )));
            }
            let port = self.session.inputs().iter().find(|input| input.name == name)
                .ok_or_else(|| ModelIoError::InvalidArgument(format!("MTP recurrent input '{name}' is absent from the loaded graph; correct its explicit recurrence binding")))?;
            if value.dtype() != port.dtype
                || value.shape().len() != port.shape.len()
                || port
                    .shape
                    .iter()
                    .zip(value.shape())
                    .any(|(&declared, &actual)| declared >= 0 && declared != actual)
            {
                return Err(ModelIoError::InvalidArgument(format!(
                    "MTP recurrent input '{name}' shape/dtype differs from its declared graph port; restore the matching complete cell"
                )));
            }
            inputs.push((name, value));
        }
        let outputs = self.session.run(&inputs)?;
        if outputs.len() != self.session.output_names().len() {
            return Err(ModelIoError::InvalidArgument(format!(
                "MTP executor returned {} values for {} declared outputs; repair the backend output mapping",
                outputs.len(),
                self.session.output_names().len()
            )));
        }
        let mut mtp_hidden = None;
        let mut mtp_state = None;
        let present_to_past = self
            .kv_pairs
            .iter()
            .map(|pair| (pair.present.as_str(), pair.past.as_str()))
            .collect::<HashMap<_, _>>();
        let mut next_kv = HashMap::with_capacity(self.kv_pairs.len());
        for (name, value) in self.session.output_names().iter().zip(outputs) {
            capture(name, crate::ProposalTensorView { value: &value })?;
            if *name == self.head.io.hidden_output {
                mtp_hidden = Some(self.session.materialize_f32_on_host(&value)?);
            } else if self.head.io.state_output.as_deref() == Some(name.as_str()) {
                mtp_state = Some(self.session.materialize_f32_on_host(&value)?);
            } else if let Some(past_name) = present_to_past.get(name.as_str()) {
                next_kv.insert((*past_name).to_string(), Arc::new(value));
            }
        }

        let hidden = mtp_hidden.ok_or_else(|| {
            ModelIoError::InvalidArgument(format!(
                "MTP head did not produce '{}'",
                self.head.io.hidden_output
            ))
        })?;
        let state = match mtp_state {
            Some(state) => state,
            None if self.head.hc_mult == 1 => hidden.clone(),
            None => {
                return Err(ModelIoError::InvalidArgument(format!(
                    "MTP head did not produce recurrent state '{}' for hc_mult {}",
                    self.head.io.state_output.as_deref().unwrap_or("mtp_state"),
                    self.head.hc_mult
                )));
            }
        };
        if hidden.len() != inputs_embeds.len() {
            return Err(ModelIoError::InvalidArgument(format!(
                "MTP hidden output length {} != expected {}",
                hidden.len(),
                inputs_embeds.len()
            )));
        }
        if state.len() != expected_state_len {
            return Err(ModelIoError::InvalidArgument(format!(
                "MTP state output length {} != expected {}",
                state.len(),
                expected_state_len
            )));
        }
        self.commit_cache(step.total, next_kv)?;
        Ok(MtpStepOutput { hidden, state })
    }
}
#[cfg(test)]
mod executor_contract_tests {
    use super::*;
    use nxrt_model_io::GraphIoMetadata;

    struct Head {
        io: GraphIoMetadata,
        runs: usize,
    }
    impl GraphIo for Head {
        fn inputs(&self) -> &[TensorInfo] {
            self.io.inputs()
        }
        fn outputs(&self) -> &[TensorInfo] {
            self.io.outputs()
        }
        fn input_names(&self) -> &[String] {
            self.io.input_names()
        }
        fn output_names(&self) -> &[String] {
            self.io.output_names()
        }
    }
    impl ProposerGraphExecution for Head {
        fn run(&mut self, inputs: &[(&str, &Value)]) -> nxrt_model_io::Result<Vec<Value>> {
            self.runs += 1;
            let past = inputs
                .iter()
                .find(|(n, _)| *n == "past_key_values.0.key")
                .unwrap()
                .1
                .shape()[2];
            // The second run violates the declared hidden contract. No cache
            // value or cursor from that failed step may become observable.
            let width = if self.runs == 2 { 1 } else { 2 };
            Ok(vec![
                Value::from_slice_f32(&vec![1.0; width], &[1, 1, width as i64])?,
                Value::from_slice_f32(&vec![1.0; (past as usize + 1) * 2], &[1, 1, past + 1, 2])?,
            ])
        }
    }
    fn head() -> Head {
        let tensor = |name: &str, shape: &[i64]| TensorInfo {
            name: name.into(),
            dtype: DataType::Float32,
            shape: shape.to_vec(),
        };
        Head {
            runs: 0,
            io: GraphIoMetadata::new(
                vec![
                    tensor("inputs_embeds", &[1, 1, 2]),
                    tensor("hidden_states", &[1, 1, 2]),
                    tensor("past_key_values.0.key", &[1, 1, -1, 2]),
                ],
                vec![
                    tensor("mtp_hidden", &[1, 1, 2]),
                    tensor("present.0.key", &[1, 1, -1, 2]),
                ],
            ),
        }
    }
    #[test]
    fn executor_failure_does_not_commit_draft_cache() -> Result<()> {
        let mut decode = ProposalSession::<RecurrentHead>::from_executor(
            Box::new(head()),
            MtpDecodeOptions {
                kv_mode: ProposalCacheMode::GrowCache,
                ..Default::default()
            },
        )?;
        decode.step(&[1.0, 2.0], &[0.0, 0.0], 0)?;
        assert_eq!(decode.past_len(), 1);
        let error = decode.step(&[1.0, 2.0], &[0.0, 0.0], 1).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("MTP hidden output length 1 != expected 2")
        );
        assert_eq!(decode.past_len(), 1);
        decode.step(&[1.0, 2.0], &[0.0, 0.0], 1)?;
        assert_eq!(decode.past_len(), 2);
        let complete = decode.snapshot_past();
        decode.rewind(2)?;
        assert!(complete.shares_cache_storage(&decode.snapshot_past()));
        decode.rewind(1)?;
        let prefix = decode.snapshot_past();
        assert_eq!(
            prefix.tensor("past_key_values.0.key").unwrap().shape()[2],
            1
        );
        assert_eq!(
            complete.tensor("past_key_values.0.key").unwrap().shape()[2],
            2
        );
        assert!(decode.rewind(3).is_err());
        assert!(decode.snapshot_past().shares_cache_storage(&prefix));
        decode.reset();
        assert!(decode.snapshot_past().is_empty());
        decode.restore_past(&complete)?;
        assert!(complete.shares_cache_storage(&decode.snapshot_past()));
        Ok(())
    }
}
