//! Backend-independent low-level EAGLE-3 draft-head execution.
//!
//! The head consumes a target token embedding, concatenated declared target
//! hidden states, and the previously recycled draft hidden state. It produces
//! draft logits plus the hidden state to recycle into the next autoregressive
//! draft step.

#![allow(clippy::arc_with_non_send_sync)]

use crate::ProposalSession;
use std::collections::HashMap;
use std::sync::Arc;

#[cfg(test)]
use nxrt_metadata::ProposalCacheMode;
use nxrt_mobius::proposal::eagle3::Eagle3DecodeOptions;
use nxrt_mobius::proposal::eagle3::{Eagle3HeadSignature, Eagle3Io, detect_eagle3_head};
#[cfg(test)]
use nxrt_model_io::{DataType, GraphIo, TensorInfo};
use nxrt_model_io::{ModelIoError, Result, Value, interop::ProposerGraphExecution};

/// Outputs from one EAGLE-3 draft-head forward.
#[derive(Debug, Clone, PartialEq)]
pub struct Eagle3StepOutput {
    /// Last-position draft logits.
    pub logits: Vec<f32>,
    /// Hidden state to recycle into the next draft step.
    pub hidden: Vec<f32>,
}

/// Admitted feature fusion and recycling bindings.
pub struct FeatureDraft {
    signature: Eagle3HeadSignature,
    io: Eagle3Io,
}

impl<'a> ProposalSession<'a, FeatureDraft> {
    /// Admit an actual graph backend under the same declared EAGLE port contract.
    pub fn from_executor(
        session: Box<dyn ProposerGraphExecution + 'a>,
        options: Eagle3DecodeOptions,
    ) -> Result<Self> {
        if options.batch_size != 1 {
            return Err(ModelIoError::InvalidArgument(format!(
                "EAGLE-3 proposal execution requires batch_size=1, got {}; select a single-sequence proposal",
                options.batch_size
            )));
        }
        let (signature, kv_pairs, io) = detect_eagle3_head(session.as_ref()).map_err(|e| ModelIoError::InvalidArgument(e.to_string()))?.ok_or_else(|| ModelIoError::InvalidArgument(
            "EAGLE-3 head requires declared inputs_embeds, fused_hidden, recycled_hidden, draft_logits and next_hidden ports; repair the exported graph contract".into()))?;
        Ok(Self::bind(
            session,
            FeatureDraft { signature, io },
            options.kv_mode,
            options.batch_size,
            kv_pairs,
        ))
    }
    /// The introspected head signature.
    pub fn signature(&self) -> &Eagle3HeadSignature {
        &self.head.signature
    }

    /// Host descriptor storage retained by one cache map/boundary. Tensor
    /// storage itself remains owned by its actual graph allocator.
    pub fn cache_descriptor_bytes(&self) -> Result<u64> {
        let slots = self
            .kv_pairs
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_next_power_of_two())
            .ok_or_else(|| {
                ModelIoError::InvalidArgument(
                    "EAGLE-3 cache map capacity overflows; reduce its declared ports".into(),
                )
            })?;
        let strings = self.kv_pairs.iter().try_fold(0usize, |n, pair| {
            n.checked_add(pair.past.len()).ok_or_else(|| {
                ModelIoError::InvalidArgument(
                    "EAGLE-3 cache names overflow; shorten graph port names".into(),
                )
            })
        })?;
        let bytes = slots
            .checked_mul(std::mem::size_of::<(String, Arc<Value>)>() + std::mem::size_of::<usize>())
            .and_then(|n| n.checked_add(strings))
            .and_then(|n| n.checked_add(std::mem::size_of::<HashMap<String, Arc<Value>>>()))
            .ok_or_else(|| {
                ModelIoError::InvalidArgument(
                    "EAGLE-3 cache descriptors overflow; reduce its declared ports".into(),
                )
            })?;
        u64::try_from(bytes).map_err(|_| {
            ModelIoError::InvalidArgument(
                "EAGLE-3 cache descriptors exceed portable byte counts".into(),
            )
        })
    }
    /// Explicit upper bound for the one-token runner's temporary host inputs
    /// and copied logits/hidden rows, based solely on admitted port geometry.
    pub fn host_workspace_bytes(&self) -> Result<u64> {
        let fail = || {
            ModelIoError::InvalidArgument("EAGLE-3 one-token host workspace overflows its declared port geometry; reduce its hidden/vocabulary dimensions or cache".into())
        };
        let signature = &self.head.signature;
        // Three input-value buffers coexist with returned logits/hidden rows.
        // Materializing the last row transiently holds one additional full row.
        let floats = signature
            .hidden_size
            .checked_mul(2)
            .and_then(|n| n.checked_add(signature.fused_hidden_size))
            .and_then(|n| n.checked_add(signature.draft_vocab_size))
            .and_then(|n| n.checked_add(signature.hidden_size))
            .and_then(|n| n.checked_add(signature.hidden_size.max(signature.draft_vocab_size)))
            .ok_or_else(fail)?;
        let float_bytes = floats
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(fail)?;
        let mask = if self.head.io.mask_input.is_some() {
            self.past_len().checked_add(1).ok_or_else(fail)?
        } else {
            0
        };
        let positions = usize::from(self.head.io.position_input.is_some());
        // from_slice_i64 copies each freshly authored mask/position vector.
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
            .checked_add(3 + usize::from(self.head.io.mask_input.is_some()) + positions)
            .ok_or_else(fail)?;
        let input_descriptors = ports
            .checked_mul(2)
            .and_then(|n| n.checked_mul(std::mem::size_of::<(&str, &Value)>()))
            .ok_or_else(fail)?;
        let mut value_descriptors = 3usize
            .checked_mul(3 * std::mem::size_of::<i64>())
            .ok_or_else(fail)?;
        for pair in &self.kv_pairs {
            value_descriptors = value_descriptors
                .checked_add(std::mem::size_of::<(String, Arc<Value>)>())
                .and_then(|n| n.checked_add(pair.past.len()))
                .and_then(|n| {
                    n.checked_add(std::mem::size_of::<Value>() + 2 * std::mem::size_of::<usize>())
                })
                .and_then(|n| n.checked_add(pair.input.shape.len() * std::mem::size_of::<i64>()))
                .ok_or_else(fail)?;
        }
        let bytes = float_bytes
            .checked_add(integers)
            .and_then(|n| n.checked_add(input_descriptors))
            .and_then(|n| n.checked_add(value_descriptors))
            .ok_or_else(fail)?;
        u64::try_from(bytes)
            .ok()
            .and_then(|n| n.checked_add(self.cache_descriptor_bytes().ok()?))
            .ok_or_else(fail)
    }
    /// Run one draft-head forward.
    ///
    /// Inputs are row-major tensors with shapes `[1, T, H]`, `[1, T, F]`,
    /// and `[1, T, H]`, respectively.
    pub fn step(
        &mut self,
        inputs_embeds: &[f32],
        fused_hidden: &[f32],
        recycled_hidden: &[f32],
        position_start: i64,
    ) -> Result<Eagle3StepOutput> {
        let hidden = self.head.signature.hidden_size;
        if inputs_embeds.is_empty() || !inputs_embeds.len().is_multiple_of(hidden) {
            return Err(ModelIoError::InvalidArgument(format!(
                "inputs_embeds length {} must be a non-zero multiple of hidden {hidden}",
                inputs_embeds.len()
            )));
        }
        let seq_len = inputs_embeds.len() / hidden;
        if recycled_hidden.len() != inputs_embeds.len() {
            return Err(ModelIoError::InvalidArgument(
                "recycled_hidden length must match inputs_embeds length".into(),
            ));
        }
        let expected_fused = seq_len
            .checked_mul(self.head.signature.fused_hidden_size)
            .ok_or_else(|| {
                ModelIoError::InvalidArgument(
                    "EAGLE-3 sequence/fused-hidden geometry overflows; reduce the proposal width"
                        .into(),
                )
            })?;
        if fused_hidden.len() != expected_fused {
            return Err(ModelIoError::InvalidArgument(format!(
                "fused_hidden length {} != sequence {seq_len} * fused hidden {}",
                fused_hidden.len(),
                self.head.signature.fused_hidden_size
            )));
        }

        let seq_i64 = i64::try_from(seq_len)
            .map_err(|_| ModelIoError::InvalidArgument("seq_len exceeds i64".into()))?;
        let embeds = Value::from_f32_slice_as(
            inputs_embeds,
            &[self.batch_size, seq_i64, hidden as i64],
            self.head.signature.activation_dtype,
        )?;
        let fused = Value::from_f32_slice_as(
            fused_hidden,
            &[
                self.batch_size,
                seq_i64,
                self.head.signature.fused_hidden_size as i64,
            ],
            self.head.signature.activation_dtype,
        )?;
        let recycled = Value::from_f32_slice_as(
            recycled_hidden,
            &[self.batch_size, seq_i64, hidden as i64],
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
            (self.head.io.fused_hidden_input.as_str(), &fused),
            (self.head.io.recycled_hidden_input.as_str(), &recycled),
        ];
        step.extend(&mut inputs);
        let outputs = self.session.run(&inputs)?;
        if outputs.len() != self.session.output_names().len() {
            return Err(ModelIoError::InvalidArgument(format!(
                "EAGLE-3 graph returned {} outputs for {} declared ports; repair the executor output mapping",
                outputs.len(),
                self.session.output_names().len()
            )));
        }
        let present_to_past = self
            .kv_pairs
            .iter()
            .map(|pair| (pair.present.as_str(), pair.past.as_str()))
            .collect::<HashMap<_, _>>();
        let mut next_kv = HashMap::with_capacity(self.kv_pairs.len());
        let mut logits = None;
        let mut next_hidden = None;
        for (name, value) in self.session.output_names().iter().zip(outputs) {
            if *name == self.head.io.logits_output {
                logits = Some(last_row_f32(
                    self.session.materialize_f32_on_host(&value)?,
                    self.head.signature.draft_vocab_size,
                    seq_len,
                    &self.head.io.logits_output,
                )?);
            } else if *name == self.head.io.hidden_output {
                next_hidden = Some(last_row_f32(
                    self.session.materialize_f32_on_host(&value)?,
                    self.head.signature.hidden_size,
                    seq_len,
                    &self.head.io.hidden_output,
                )?);
            } else if let Some(past_name) = present_to_past.get(name.as_str()) {
                next_kv.insert((*past_name).to_string(), Arc::new(value));
            }
        }
        let output = Eagle3StepOutput {
            logits: logits.ok_or_else(|| {
                ModelIoError::InvalidArgument("EAGLE-3 head did not produce draft_logits".into())
            })?,
            hidden: next_hidden.ok_or_else(|| {
                ModelIoError::InvalidArgument("EAGLE-3 head did not produce next_hidden".into())
            })?,
        };
        self.commit_cache(step.total, next_kv)?;
        Ok(output)
    }
}
fn last_row_f32(data: Vec<f32>, width: usize, rows: usize, output: &str) -> Result<Vec<f32>> {
    let expected=rows.checked_mul(width).ok_or_else(||ModelIoError::InvalidArgument(format!("EAGLE-3 output '{output}' sequence/width element count overflows; reduce its proposal width")))?;
    if width == 0 || rows == 0 || data.len() != expected {
        return Err(ModelIoError::InvalidArgument(format!(
            "EAGLE-3 output '{output}' has {} elements, expected sequence {rows} * width {width}; export the declared one-output-row-per-input head contract",
            data.len()
        )));
    }
    Ok(data[data.len() - width..].to_vec())
}

#[cfg(test)]
mod backend_execution_tests {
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
            let named = |name| inputs.iter().find(|(n, _)| *n == name).unwrap().1;
            assert_eq!(named("inputs_embeds").to_vec_f32_lossy()?, &[1.0, 2.0]);
            assert_eq!(
                named("fused_hidden").to_vec_f32_lossy()?,
                &[3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
            );
            assert_eq!(named("recycled_hidden").to_vec_f32_lossy()?, &[9.0, 10.0]);
            let past = named("past_key_values.0.key").shape()[2];
            let width = if self.runs == 2 { 1 } else { 3 };
            Ok(vec![
                Value::from_slice_f32(&vec![1.0; width], &[1, 1, width as i64])?,
                Value::from_slice_f32(&[4.0, 5.0], &[1, 1, 2])?,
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
                    tensor("fused_hidden", &[1, 1, 6]),
                    tensor("recycled_hidden", &[1, 1, 2]),
                    tensor("past_key_values.0.key", &[1, 1, -1, 2]),
                ],
                vec![
                    tensor("draft_logits", &[1, 1, 3]),
                    tensor("next_hidden", &[1, 1, 2]),
                    tensor("present.0.key", &[1, 1, -1, 2]),
                ],
            ),
        }
    }
    #[test]
    fn backend_executor_receives_complete_hidden_ports_and_failed_output_keeps_cache() -> Result<()>
    {
        let mut decode = ProposalSession::<FeatureDraft>::from_executor(
            Box::new(head()),
            Eagle3DecodeOptions {
                kv_mode: ProposalCacheMode::GrowCache,
                ..Default::default()
            },
        )?;
        let step = |decode: &mut ProposalSession<'_, FeatureDraft>| {
            decode.step(
                &[1.0, 2.0],
                &[3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                &[9.0, 10.0],
                0,
            )
        };
        // Reject overflowing positions before calling the backend or updating KV.
        assert!(
            decode
                .step(&[1.; 4], &[1.; 12], &[1.; 4], i64::MAX)
                .is_err()
        );
        assert_eq!(decode.past_len(), 0);
        assert_eq!(step(&mut decode)?.hidden, vec![4.0, 5.0]);
        assert_eq!(decode.past_len(), 1);
        assert!(
            step(&mut decode)
                .unwrap_err()
                .to_string()
                .contains("expected sequence 1 * width 3")
        );
        assert_eq!(decode.past_len(), 1);
        step(&mut decode)?;
        assert_eq!(decode.past_len(), 2);
        let complete = decode.snapshot_past();
        decode.rewind(2)?;
        assert!(complete.shares_cache_storage(&decode.snapshot_past()));
        decode.rewind(1)?;
        let prefix = decode.snapshot_past();
        let mut other = ProposalSession::<FeatureDraft>::from_executor(
            Box::new(head()),
            Eagle3DecodeOptions {
                kv_mode: ProposalCacheMode::GrowCache,
                ..Default::default()
            },
        )?;
        assert!(other.restore_past(&prefix).is_err());
        assert_eq!(other.past_len(), 0);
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
    #[test]
    fn backend_executor_admission_rejects_unsupported_batch_before_execution() {
        let result = ProposalSession::<FeatureDraft>::from_executor(
            Box::new(head()),
            Eagle3DecodeOptions {
                batch_size: 2,
                ..Default::default()
            },
        );
        assert!(result.err().unwrap().to_string().contains("batch_size=1"));
    }
}
