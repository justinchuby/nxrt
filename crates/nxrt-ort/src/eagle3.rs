//! Backend-independent low-level EAGLE-3 draft-head execution.
//!
//! The head consumes a target token embedding, concatenated declared target
//! hidden states, and the previously recycled draft hidden state. It produces
//! draft logits plus the hidden state to recycle into the next autoregressive
//! draft step.

#![allow(clippy::arc_with_non_send_sync)]

use std::collections::HashMap;
use std::sync::Arc;

use crate::session_owner::OrtSessionOwner;
use crate::{
    DataType, GraphIo, OrtError, ProposerGraphExecution, Result, Session, TensorInfo, Value,
};
use nxrt_metadata::ProposalCacheMode;
use nxrt_mobius::proposal::{
    CachePair,
    eagle3::{Eagle3HeadSignature, detect_eagle3_head},
};

/// Options for [`Eagle3DecodeSession`].
#[derive(Debug, Clone)]
pub struct Eagle3DecodeOptions {
    /// Internal draft-cache strategy.
    pub kv_mode: ProposalCacheMode,
    /// Leading batch axis for activation and cache tensors in this proposal ABI.
    /// The speculative proposer currently admits one sequence; all remaining
    /// cache geometry is resolved independently from each declared tensor.
    pub batch_size: i64,
}

impl Default for Eagle3DecodeOptions {
    fn default() -> Self {
        Self {
            kv_mode: ProposalCacheMode::HiddenThreaded,
            batch_size: 1,
        }
    }
}

/// Outputs from one EAGLE-3 draft-head forward.
#[derive(Debug, Clone, PartialEq)]
pub struct Eagle3StepOutput {
    /// Last-position draft logits.
    pub logits: Vec<f32>,
    /// Hidden state to recycle into the next draft step.
    pub hidden: Vec<f32>,
}

/// Immutable, provider-bound draft-cache ownership. This includes every retained
/// KV Value; kernel state remains owned by the graph execution adapter.
#[derive(Clone)]
pub struct Eagle3PastSnapshot {
    origin: Arc<()>,
    kv: Arc<HashMap<String, Arc<Value>>>,
    len: usize,
}
/// Read-only view of retained KV. It cannot expose Value's mutable methods.
pub struct Eagle3PastTensor<'a> {
    value: &'a Value,
}
impl Eagle3PastTensor<'_> {
    pub fn shape(&self) -> &[i64] {
        self.value.shape()
    }
    pub fn dtype(&self) -> DataType {
        self.value.dtype()
    }
    pub fn as_raw_bytes(&self) -> Result<&[u8]> {
        self.value.as_raw_bytes().map_err(Into::into)
    }
}
impl Eagle3PastSnapshot {
    pub fn shares_cache_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.origin, &other.origin) && Arc::ptr_eq(&self.kv, &other.kv)
    }

    pub fn tensors(&self) -> impl Iterator<Item = (&str, Eagle3PastTensor<'_>)> {
        self.kv.iter().map(|(name, value)| {
            (
                name.as_str(),
                Eagle3PastTensor {
                    value: value.as_ref(),
                },
            )
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn payload_bytes(&self) -> Result<u64> {
        self.kv.values().try_fold(0u64, |total, value| {
            total
                .checked_add(value.as_raw_bytes()?.len() as u64)
                .ok_or_else(|| {
                    OrtError::InvalidArgument(
                        "EAGLE-3 retained KV byte count overflows; restore a smaller prefix".into(),
                    )
                })
        })
    }
}
/// Stateful runner for one EAGLE-3 draft-head forward at a time.
pub struct Eagle3DecodeSession<'a> {
    session: Box<dyn ProposerGraphExecution + 'a>,
    signature: Eagle3HeadSignature,
    mode: ProposalCacheMode,
    batch_size: i64,
    kv_pairs: Vec<CachePair>,
    current_kv: Arc<HashMap<String, Arc<Value>>>,
    origin: Arc<()>,
    kv_len: usize,
    embeds_input: String,
    fused_hidden_input: String,
    recycled_hidden_input: String,
    mask_input: Option<String>,
    position_input: Option<String>,
    logits_output: String,
    hidden_output: String,
}

impl<'a> Eagle3DecodeSession<'a> {
    /// Detect an EAGLE-3 draft-head signature from graph I/O.
    pub fn detect(session: &(impl GraphIo + ?Sized)) -> Result<Option<Eagle3HeadSignature>> {
        Ok(detect_eagle3_head(session)
            .map_err(|e| OrtError::InvalidArgument(e.to_string()))?
            .map(|(signature, _, _)| signature))
    }

    /// Create a stateful EAGLE-3 draft-head runner.
    pub fn new(session: &'a Session, options: Eagle3DecodeOptions) -> Result<Self> {
        Self::new_with_owner(OrtSessionOwner::borrowed(session), options)
    }

    /// Create a stateful EAGLE-3 runner that co-owns a shared ORT session.
    pub fn new_owned(
        session: Arc<Session>,
        options: Eagle3DecodeOptions,
    ) -> Result<Eagle3DecodeSession<'static>> {
        Eagle3DecodeSession::new_with_owner(OrtSessionOwner::shared(session), options)
    }

    fn new_with_owner(
        session_owner: OrtSessionOwner<'a>,
        options: Eagle3DecodeOptions,
    ) -> Result<Self> {
        Self::from_executor(
            Box::new(crate::proposer_graph::OrtProposerGraphExecution::new(
                session_owner,
            )?),
            options,
        )
    }

    /// Admit an actual graph backend under the same declared EAGLE port contract.
    pub fn from_executor(
        session: Box<dyn ProposerGraphExecution + 'a>,
        options: Eagle3DecodeOptions,
    ) -> Result<Self> {
        if options.batch_size != 1 {
            return Err(OrtError::InvalidArgument(format!(
                "EAGLE-3 proposal execution requires batch_size=1, got {}; select a single-sequence proposal",
                options.batch_size
            )));
        }
        let (signature, kv_pairs, io) = detect_eagle3_head(session.as_ref()).map_err(|e| OrtError::InvalidArgument(e.to_string()))?.ok_or_else(|| OrtError::InvalidArgument(
            "EAGLE-3 head requires declared inputs_embeds, fused_hidden, recycled_hidden, draft_logits and next_hidden ports; repair the exported graph contract".into()))?;
        Ok(Self {
            session,
            signature,
            mode: options.kv_mode,
            batch_size: options.batch_size,
            kv_pairs,
            current_kv: Arc::new(HashMap::new()),
            origin: Arc::new(()),
            kv_len: 0,
            embeds_input: io.embeds_input,
            fused_hidden_input: io.fused_hidden_input,
            recycled_hidden_input: io.recycled_hidden_input,
            mask_input: io.mask_input,
            position_input: io.position_input,
            logits_output: io.logits_output,
            hidden_output: io.hidden_output,
        })
    }

    /// The introspected head signature.
    pub fn signature(&self) -> &Eagle3HeadSignature {
        &self.signature
    }

    /// Selected draft-cache strategy.
    pub fn mode(&self) -> ProposalCacheMode {
        self.mode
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
                OrtError::InvalidArgument(
                    "EAGLE-3 cache map capacity overflows; reduce its declared ports".into(),
                )
            })?;
        let strings = self.kv_pairs.iter().try_fold(0usize, |n, pair| {
            n.checked_add(pair.past.len()).ok_or_else(|| {
                OrtError::InvalidArgument(
                    "EAGLE-3 cache names overflow; shorten graph port names".into(),
                )
            })
        })?;
        let bytes = slots
            .checked_mul(std::mem::size_of::<(String, Arc<Value>)>() + std::mem::size_of::<usize>())
            .and_then(|n| n.checked_add(strings))
            .and_then(|n| n.checked_add(std::mem::size_of::<HashMap<String, Arc<Value>>>()))
            .ok_or_else(|| {
                OrtError::InvalidArgument(
                    "EAGLE-3 cache descriptors overflow; reduce its declared ports".into(),
                )
            })?;
        u64::try_from(bytes).map_err(|_| {
            OrtError::InvalidArgument(
                "EAGLE-3 cache descriptors exceed portable byte counts".into(),
            )
        })
    }
    /// Explicit upper bound for the one-token runner's temporary host inputs
    /// and copied logits/hidden rows, based solely on admitted port geometry.
    pub fn host_workspace_bytes(&self) -> Result<u64> {
        let fail = || {
            OrtError::InvalidArgument("EAGLE-3 one-token host workspace overflows its declared port geometry; reduce its hidden/vocabulary dimensions or cache".into())
        };
        let signature = &self.signature;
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
        let mask = if self.mask_input.is_some() {
            self.kv_len.checked_add(1).ok_or_else(fail)?
        } else {
            0
        };
        let positions = usize::from(self.position_input.is_some());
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
            .checked_add(3 + usize::from(self.mask_input.is_some()) + positions)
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
    /// Capture values without copying or detaching their actual storage owners.
    pub fn snapshot_past(&self) -> Eagle3PastSnapshot {
        Eagle3PastSnapshot {
            origin: self.origin.clone(),
            kv: self.current_kv.clone(),
            len: self.kv_len,
        }
    }
    pub fn validate_past(&self, snapshot: &Eagle3PastSnapshot) -> Result<()> {
        if !Arc::ptr_eq(&self.origin, &snapshot.origin) {
            return Err(OrtError::InvalidArgument("EAGLE-3 cache belongs to another actual head runner; restore through its original provider or a validated portable import".into()));
        }
        if snapshot.kv.len()
            != if snapshot.len == 0 || self.mode == ProposalCacheMode::HiddenThreaded {
                0
            } else {
                self.kv_pairs.len()
            }
        {
            return Err(OrtError::InvalidArgument("EAGLE-3 cache inventory differs from its materialized cursor; restore a complete boundary".into()));
        }
        for pair in &self.kv_pairs {
            if let Some(value) = snapshot.kv.get(&pair.past)
                && (value.dtype() != pair.input.dtype
                    || value.shape().len() != pair.input.shape.len()
                    || value.shape()[pair.seq_axis] != i64::try_from(snapshot.len).map_err(|_|OrtError::InvalidArgument("EAGLE-3 cache cursor exceeds signed tensor dimensions; restore a smaller prefix".into()))?
                    || pair.input.shape.iter().enumerate().any(|(axis,&dim)|axis!=pair.seq_axis&&dim>0&&value.shape()[axis]!=dim))
                {
                    return Err(OrtError::InvalidArgument(format!(
                        "EAGLE-3 cache '{}' shape/dtype differs from its declared head contract; restore an intact boundary",
                        pair.past
                    )));
            }
        }
        Ok(())
    }
    pub fn restore_past(&mut self, snapshot: &Eagle3PastSnapshot) -> Result<()> {
        self.validate_past(snapshot)?;
        self.current_kv = snapshot.kv.clone();
        self.kv_len = snapshot.len;
        Ok(())
    }
    /// Current internal draft-cache length.
    pub fn past_len(&self) -> usize {
        self.kv_len
    }

    /// Drop all internal draft state.
    pub fn reset(&mut self) {
        self.current_kv = Arc::new(HashMap::new());
        self.kv_len = 0;
    }

    /// Rewind the internal draft cache to an accepted prefix.
    pub fn rewind(&mut self, target_len: usize) -> Result<()> {
        if target_len > self.kv_len {
            return Err(OrtError::InvalidArgument(format!(
                "cannot rewind EAGLE-3 cache from {} to larger length {}",
                self.kv_len, target_len
            )));
        }
        if self.mode == ProposalCacheMode::HiddenThreaded {
            self.kv_len = target_len;
            return Ok(());
        }
        if target_len == 0 {
            self.reset();
            return Ok(());
        }
        let mut rewound = HashMap::with_capacity(self.current_kv.len());
        for pair in &self.kv_pairs {
            let value = self.current_kv.get(&pair.past).ok_or_else(|| {
                OrtError::InvalidArgument(format!("missing EAGLE-3 KV tensor '{}'", pair.past))
            })?;
            let mut shape = value.shape().to_vec();
            shape[pair.seq_axis] = i64::try_from(target_len)
                .map_err(|_| OrtError::InvalidArgument("rewind length exceeds i64".into()))?;
            let prefix_is_contiguous = shape.iter().take(pair.seq_axis).all(|&dim| dim == 1);
            if !prefix_is_contiguous {
                return Err(OrtError::InvalidArgument(
                    "EAGLE-3 KV rewind requires a leading batch of 1".into(),
                ));
            }
            rewound.insert(
                pair.past.clone(),
                Arc::new(Value::alias_with_shape(Arc::clone(value), &shape)?),
            );
        }
        self.current_kv = Arc::new(rewound);
        self.kv_len = target_len;
        Ok(())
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
        let hidden = self.signature.hidden_size;
        if inputs_embeds.is_empty() || !inputs_embeds.len().is_multiple_of(hidden) {
            return Err(OrtError::InvalidArgument(format!(
                "inputs_embeds length {} must be a non-zero multiple of hidden {hidden}",
                inputs_embeds.len()
            )));
        }
        let seq_len = inputs_embeds.len() / hidden;
        if recycled_hidden.len() != inputs_embeds.len() {
            return Err(OrtError::InvalidArgument(
                "recycled_hidden length must match inputs_embeds length".into(),
            ));
        }
        let expected_fused = seq_len
            .checked_mul(self.signature.fused_hidden_size)
            .ok_or_else(|| {
                OrtError::InvalidArgument(
                    "EAGLE-3 sequence/fused-hidden geometry overflows; reduce the proposal width"
                        .into(),
                )
            })?;
        if fused_hidden.len() != expected_fused {
            return Err(OrtError::InvalidArgument(format!(
                "fused_hidden length {} != sequence {seq_len} * fused hidden {}",
                fused_hidden.len(),
                self.signature.fused_hidden_size
            )));
        }

        let seq_i64 = i64::try_from(seq_len)
            .map_err(|_| OrtError::InvalidArgument("seq_len exceeds i64".into()))?;
        let embeds = Value::from_f32_slice_as(
            inputs_embeds,
            &[self.batch_size, seq_i64, hidden as i64],
            self.signature.activation_dtype,
        )?;
        let fused = Value::from_f32_slice_as(
            fused_hidden,
            &[
                self.batch_size,
                seq_i64,
                self.signature.fused_hidden_size as i64,
            ],
            self.signature.activation_dtype,
        )?;
        let recycled = Value::from_f32_slice_as(
            recycled_hidden,
            &[self.batch_size, seq_i64, hidden as i64],
            self.signature.activation_dtype,
        )?;

        let past = if self.mode == ProposalCacheMode::GrowCache {
            self.kv_len
        } else {
            0
        };
        let total = past.checked_add(seq_len).ok_or_else(|| {
            OrtError::InvalidArgument(
                "EAGLE-3 cache/sequence length overflows; reduce the retained prefix".into(),
            )
        })?;
        let mask = if self.mask_input.is_some() {
            let data = vec![1i64; self.batch_size as usize * total];
            Some(Value::from_slice_i64(
                &data,
                &[self.batch_size, total as i64],
            )?)
        } else {
            None
        };
        let positions = if self.position_input.is_some() {
            let mut data = Vec::with_capacity(self.batch_size as usize * seq_len);
            for _ in 0..self.batch_size {
                for offset in 0..seq_len as i64 {
                    data.push(position_start + offset);
                }
            }
            Some(Value::from_slice_i64(&data, &[self.batch_size, seq_i64])?)
        } else {
            None
        };

        let mut inputs = vec![
            (self.embeds_input.as_str(), &embeds),
            (self.fused_hidden_input.as_str(), &fused),
            (self.recycled_hidden_input.as_str(), &recycled),
        ];
        if let (Some(name), Some(value)) = (self.mask_input.as_ref(), mask.as_ref()) {
            inputs.push((name.as_str(), value));
        }
        if let (Some(name), Some(value)) = (self.position_input.as_ref(), positions.as_ref()) {
            inputs.push((name.as_str(), value));
        }
        let kv = self.kv_inputs()?;
        inputs.extend(
            kv.iter()
                .map(|(name, value)| (name.as_str(), value.as_ref())),
        );
        let outputs = self.session.run(&inputs)?;
        if outputs.len() != self.session.output_names().len() {
            return Err(OrtError::InvalidArgument(format!(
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
            if *name == self.logits_output {
                logits = Some(last_row_f32(
                    self.session.materialize_f32_on_host(&value)?,
                    self.signature.draft_vocab_size,
                    seq_len,
                    &self.logits_output,
                )?);
            } else if *name == self.hidden_output {
                next_hidden = Some(last_row_f32(
                    self.session.materialize_f32_on_host(&value)?,
                    self.signature.hidden_size,
                    seq_len,
                    &self.hidden_output,
                )?);
            } else if let Some(past_name) = present_to_past.get(name.as_str()) {
                next_kv.insert((*past_name).to_string(), Arc::new(value));
            }
        }
        if self.mode == ProposalCacheMode::GrowCache {
            let candidate = Eagle3PastSnapshot {
                origin: self.origin.clone(),
                kv: Arc::new(next_kv),
                len: total,
            };
            self.validate_past(&candidate)?;
            self.current_kv = candidate.kv;
            self.kv_len = total;
        }
        Ok(Eagle3StepOutput {
            logits: logits.ok_or_else(|| {
                OrtError::InvalidArgument("EAGLE-3 head did not produce draft_logits".into())
            })?,
            hidden: next_hidden.ok_or_else(|| {
                OrtError::InvalidArgument("EAGLE-3 head did not produce next_hidden".into())
            })?,
        })
    }

    fn kv_inputs(&self) -> Result<Vec<(String, Arc<Value>)>> {
        let mut inputs = Vec::with_capacity(self.kv_pairs.len());
        for pair in &self.kv_pairs {
            let value = if self.mode == ProposalCacheMode::GrowCache
                && let Some(value) = self.current_kv.get(&pair.past)
            {
                Arc::clone(value)
            } else {
                Arc::new(empty_past_value(
                    &pair.input,
                    pair.seq_axis,
                    self.batch_size,
                )?)
            };
            inputs.push((pair.past.clone(), value));
        }
        Ok(inputs)
    }
}

fn empty_past_value(info: &TensorInfo, seq_axis: usize, batch_size: i64) -> Result<Value> {
    let mut shape = Vec::with_capacity(info.shape.len());
    for (axis, &dim) in info.shape.iter().enumerate() {
        let value = if axis == 0 {
            batch_size
        } else if axis == seq_axis {
            0
        } else if dim > 0 {
            dim
        } else {
            return Err(OrtError::InvalidArgument(format!(
                "cannot infer static dimension {axis} for empty EAGLE-3 KV input '{}'",
                info.name
            )));
        };
        shape.push(value);
    }
    Value::empty(&shape, info.dtype).map_err(Into::into)
}

fn last_row_f32(data: Vec<f32>, width: usize, rows: usize, output: &str) -> Result<Vec<f32>> {
    let expected=rows.checked_mul(width).ok_or_else(||OrtError::InvalidArgument(format!("EAGLE-3 output '{output}' sequence/width element count overflows; reduce its proposal width")))?;
    if width == 0 || rows == 0 || data.len() != expected {
        return Err(OrtError::InvalidArgument(format!(
            "EAGLE-3 output '{output}' has {} elements, expected sequence {rows} * width {width}; export the declared one-output-row-per-input head contract",
            data.len()
        )));
    }
    Ok(data[data.len() - width..].to_vec())
}

impl Eagle3PastSnapshot {
    pub fn tensor(&self, name: &str) -> Option<Eagle3PastTensor<'_>> {
        self.kv.get(name).map(|value| Eagle3PastTensor {
            value: value.as_ref(),
        })
    }
}
impl Eagle3DecodeSession<'_> {
    pub fn batch_size(&self) -> i64 {
        self.batch_size
    }
    pub fn cache_inputs(&self) -> impl Iterator<Item = (&str, DataType, &[i64], usize)> {
        self.kv_pairs.iter().map(|pair| {
            (
                pair.past.as_str(),
                pair.input.dtype,
                pair.input.shape.as_slice(),
                pair.seq_axis,
            )
        })
    }
    /// Construct a separate provider-bound capsule without mutating the live head.
    /// The caller admits all tensor and map storage before entering this method.
    pub fn import_past_snapshot(
        &self,
        len: usize,
        tensors: Vec<(String, Value)>,
    ) -> Result<Eagle3PastSnapshot> {
        let mut kv = HashMap::new();
        kv.try_reserve(tensors.len()).map_err(|error| OrtError::InvalidArgument(format!("EAGLE-3 imported cache map allocation failed after admission: {error}; release Host headroom or restore a smaller frame")))?;
        for (name, value) in tensors {
            if !self.kv_pairs.iter().any(|pair| pair.past == name) || kv.contains_key(&name) {
                return Err(OrtError::InvalidArgument(format!(
                    "EAGLE-3 imported cache '{name}' is undeclared or duplicated; restore the original complete cache inventory"
                )));
            }
            kv.insert(name, Arc::new(value));
        }
        let snapshot = Eagle3PastSnapshot {
            origin: self.origin.clone(),
            kv: Arc::new(kv),
            len,
        };
        self.validate_past(&snapshot)?;
        Ok(snapshot)
    }
}

#[cfg(test)]
mod backend_execution_tests {
    use super::*;
    use crate::GraphIoMetadata;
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
        let mut decode = Eagle3DecodeSession::from_executor(
            Box::new(head()),
            Eagle3DecodeOptions {
                kv_mode: ProposalCacheMode::GrowCache,
                ..Default::default()
            },
        )?;
        let step = |decode: &mut Eagle3DecodeSession<'_>| {
            decode.step(
                &[1.0, 2.0],
                &[3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                &[9.0, 10.0],
                0,
            )
        };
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
        Ok(())
    }
    #[test]
    fn backend_executor_admission_rejects_unsupported_batch_before_execution() {
        let result = Eagle3DecodeSession::from_executor(
            Box::new(head()),
            Eagle3DecodeOptions {
                batch_size: 2,
                ..Default::default()
            },
        );
        assert!(result.err().unwrap().to_string().contains("batch_size=1"));
    }
}
