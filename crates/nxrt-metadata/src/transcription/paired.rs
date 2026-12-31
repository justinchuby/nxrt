//! Paired encoder/decoder speech extension. Core tensor programs remain
//! usable without a speech driver. A speech consumer must admit this version.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const ID: &str = "pkg.nxrt.speech.encoder_decoder";
pub const ANALYSIS: &str = "slaney_power_hann_symmetric_zero_centered_log_add_2^-24";
pub const NORMALIZATION: &str = "per_bin_sample_std_plus_1e-5";
pub const VERSION: &str = "1";

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub frontend: Frontend,
    pub subsampling_factor: usize,
    pub prompt_prefix: [u32; 4],
    pub languages: BTreeMap<String, u32>,
    pub auto_language: u32,
    pub modes: BTreeMap<String, u32>,
    pub default_mode: String,
    pub no_speech: u32,
    pub max_length: usize,
    pub context_capacity: usize,
    pub decode_program: String,
    pub alignment: Alignment,
    pub epoch: Epoch,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Epoch {
    /// Immutable acoustic state and an independent text writer.
    Slots {
        immutable_group: String,
        append_group: String,
        mask: String,
    },
    /// Explicit tensor carries. Each logical key names an input and output.
    /// The declared axis is empty on the first decoder invocation.
    Tensors { feedback: BTreeMap<String, usize> },
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frontend {
    pub feature_size: usize,
    pub sampling_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub preemphasis: f32,
    pub max_audio_clip_s: usize,
    pub overlap_chunk_second: usize,
    pub analysis: String,
    pub normalization: String,
    pub dither: f32,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Alignment {
    pub component: String,
    pub tokenizer: String,
    pub blank: u32,
    pub classes: usize,
    pub window_frames: usize,
    pub penalty: f32,
    pub min_duration_frames: usize,
}

impl Profile {
    /// Reject unsupported signal processing or prompt semantics before running
    /// either graph. Length includes the four fixed and two selected tokens.
    pub fn validate(&self, classes: usize, eos: u32) -> Result<(), String> {
        self.frontend.validate()?;
        if !self.subsampling_factor.is_power_of_two()
            || self.subsampling_factor < 2
            || self.subsampling_factor > self.frontend.frame_limit()
        {
            return Err("invalid speech subsampling factor".into());
        }
        if self.decode_program.trim().is_empty() {
            return Err("declare the paired speech decoder workflow".into());
        }
        match &self.epoch {
            Epoch::Slots {
                immutable_group,
                append_group,
                mask,
            } if immutable_group.is_empty()
                || append_group.is_empty()
                || immutable_group == append_group
                || mask.is_empty() =>
            {
                return Err("declare distinct acoustic and text groups and a mask port".into());
            }
            Epoch::Tensors { feedback } if feedback.is_empty() => {
                return Err("declare at least one decoder feedback tensor".into());
            }
            _ => {}
        }
        let mut tokens = self
            .prompt_prefix
            .iter()
            .chain(self.languages.values())
            .chain(self.modes.values())
            .chain([&self.auto_language, &eos, &self.no_speech]);
        if !self.modes.contains_key(&self.default_mode)
            || self.languages.is_empty()
            || self
                .languages
                .keys()
                .chain(self.modes.keys())
                .any(|k| k.trim().is_empty())
            || self.max_length <= 6
            || self.max_length > self.context_capacity
            || self.no_speech == eos
            || tokens.any(|&v| v as usize >= classes)
        {
            return Err("invalid speech controls, vocabulary or generation limit".into());
        }
        let a = &self.alignment;
        if a.component.is_empty()
            || a.tokenizer.is_empty()
            || a.tokenizer == "tokenizer.json"
            || a.blank == 0
            || (a.blank as usize).checked_add(1) != Some(a.classes)
            || !a.penalty.is_finite()
            || a.penalty < 0.
            || a.min_duration_frames == 0
            || a.window_frames == 0
        {
            return Err("invalid CTC blank, vocabulary or boundary settings".into());
        }
        Ok(())
    }
    pub fn required_capacity(&self) -> usize {
        self.max_length.max(
            self.frontend
                .frame_limit()
                .div_ceil(self.subsampling_factor.max(1)),
        )
    }
    /// Check both programs against the same logical ABI at import and load.
    /// Slot names must match across programs. Physical storage stays EP-owned.
    pub fn validate_programs(
        &self,
        encode: &crate::schema::WorkflowSpec,
        decode: &crate::schema::WorkflowSpec,
        classes: usize,
    ) -> Result<(), String> {
        use crate::schema::{SlotInitializer, TensorDimension::Fixed};
        if !encode.components.contains_key(&self.alignment.component) {
            return Err("alignment component missing from the speech program".into());
        }
        let feature_dtype = encode
            .inputs
            .get("input_features")
            .ok_or("missing input_features")?
            .contract
            .dtype
            .as_str();
        let logit_dtype = decode
            .outputs
            .get("logits")
            .ok_or("missing logits")?
            .contract
            .dtype
            .as_str();
        if !is_float(feature_dtype) || !is_float(logit_dtype) {
            return Err("speech features and logits must be floating-point tensors".into());
        }
        let mut ports = vec![
            (
                encode,
                true,
                "input_features",
                feature_dtype,
                Some(self.frontend.feature_size),
            ),
            (
                encode,
                false,
                "word_timestamp_logits",
                "float32",
                Some(self.alignment.classes),
            ),
            (encode, false, "word_boundary_logits", "float32", Some(2)),
            (decode, true, "input_ids", "int64", None),
            (decode, false, "logits", logit_dtype, Some(classes)),
        ];
        if let Epoch::Slots { mask, .. } = &self.epoch {
            ports.extend([
                (encode, true, "attention_mask", "bool", None),
                (encode, false, mask.as_str(), "int32", None),
                (decode, true, mask.as_str(), "int32", None),
                (decode, true, "position_ids", "int64", None),
            ]);
        }
        for (program, input, name, dtype, tail) in ports {
            let port = if input {
                program.inputs.get(name).map(|p| &p.contract)
            } else {
                program.outputs.get(name).map(|p| &p.contract)
            }
            .ok_or_else(|| format!("missing speech port {name}"))?;
            if port.dtype != dtype
                || port.shape.len() != 2 + usize::from(tail.is_some())
                || tail.is_some_and(|k| port.shape.last() != Some(&Fixed(k as i64)))
            {
                return Err(format!(
                    "speech port {name} disagrees with declared dtype, rank or width"
                ));
            }
        }
        let (audio, text) = match &self.epoch {
            Epoch::Slots {
                immutable_group,
                append_group,
                ..
            } => (immutable_group, append_group),
            Epoch::Tensors { feedback } => return validate_feedback(encode, decode, feedback),
        };
        let produced = &encode
            .slot_groups
            .get(audio)
            .ok_or("missing audio producer")?
            .binding
            .slots;
        let readers = &decode
            .slot_groups
            .get(audio)
            .ok_or("missing audio readers")?
            .binding
            .slots;
        let history = &decode
            .slot_groups
            .get(text)
            .ok_or("missing decoder history")?
            .binding
            .slots;
        if produced.is_empty()
            || history.is_empty()
            || !produced.keys().eq(readers.keys())
            || readers.values().any(|s| {
                s.initializer != SlotInitializer::Required
                    || s.bindings.values().any(|b| b.successor.is_some())
            })
            || produced.values().chain(history.values()).any(|s| {
                s.initializer != SlotInitializer::Empty
                    || !s.bindings.values().any(|b| b.successor.is_some())
            })
        {
            return Err("speech requires matching immutable audio readers and fresh writable audio and text groups".into());
        }
        Ok(())
    }
}
impl Frontend {
    pub fn validate(&self) -> Result<(), String> {
        let f = self;
        if f.sampling_rate == 0
            || f.sampling_rate > 192000
            || f.feature_size == 0
            || f.feature_size > f.n_fft / 2 + 1
            || f.hop_length == 0
            || f.hop_length > f.win_length
            || !f.n_fft.is_power_of_two()
            || f.n_fft > 16384
            || f.win_length < 2
            || f.win_length > f.n_fft
            || !(0.0..1.).contains(&f.preemphasis)
            || !(1..=3600).contains(&f.max_audio_clip_s)
            || !(2..=8192).contains(&f.frame_limit())
            || f.overlap_chunk_second >= f.max_audio_clip_s
            || f.analysis != ANALYSIS
            || f.normalization != NORMALIZATION
            || f.dither != 0.
        {
            return Err("unsupported paired speech frontend, check rate, mel geometry, normalization and clip bounds".into());
        }
        Ok(())
    }
    pub fn frame_limit(&self) -> usize {
        self.max_audio_clip_s
            .saturating_mul(self.sampling_rate as usize)
            / self.hop_length.max(1)
    }
}

fn is_float(dtype: &str) -> bool {
    matches!(dtype, "float32" | "float16" | "bfloat16")
}

fn validate_feedback(
    encode: &crate::schema::WorkflowSpec,
    decode: &crate::schema::WorkflowSpec,
    feedback: &BTreeMap<String, usize>,
) -> Result<(), String> {
    use crate::schema::{
        TensorDimension::{Fixed, Symbol},
        WorkflowInputSource,
    };
    for w in [encode, decode] {
        if !w.slot_groups.is_empty() || !w.state.is_empty() || !w.effects.is_empty() {
            return Err(
                "tensor feedback requires independent programs without other state or effects"
                    .into(),
            );
        }
        for (name, input) in &w.inputs {
            if !matches!(&input.source, WorkflowInputSource::Application { name: key } if key == name)
            {
                return Err(format!(
                    "bind speech input {name} to its logical application name"
                ));
            }
        }
    }
    if encode.inputs.len() != 1
        || decode.inputs.len() != feedback.len() + 2
        || decode.outputs.len() != feedback.len() + 1
    {
        return Err(
            "declare every decoder carry and supply only the expected speech inputs".into(),
        );
    }
    let hidden = &encode
        .outputs
        .get("last_hidden_state")
        .ok_or("missing last_hidden_state")?
        .contract;
    let memory = &decode
        .inputs
        .get("encoder_hidden_states")
        .ok_or("missing encoder_hidden_states")?
        .contract;
    if !is_float(&hidden.dtype)
        || memory.dtype != hidden.dtype
        || hidden.shape.len() != 3
        || memory.shape.len() != 3
        || !matches!(hidden.shape.last(),Some(Fixed(n)) if *n>0)
        || memory.shape.last() != hidden.shape.last()
    {
        return Err(
            "acoustic memory needs matching rank-three floating-point contracts and a fixed channel count"
                .into(),
        );
    }
    for (key, &axis) in feedback {
        let before = &decode
            .inputs
            .get(key)
            .ok_or_else(|| format!("missing feedback input {key}"))?
            .contract;
        let after = &decode
            .outputs
            .get(key)
            .ok_or_else(|| format!("missing feedback output {key}"))?
            .contract;
        if matches!(
            key.as_str(),
            "input_ids" | "logits" | "encoder_hidden_states"
        ) || !is_float(&before.dtype)
            || after.dtype != before.dtype
            || axis >= before.shape.len()
            || after.shape.len() != before.shape.len()
            || !before
                .shape
                .iter()
                .zip(&after.shape)
                .enumerate()
                .all(|(i, (a, b))| {
                    if i == axis {
                        matches!((a, b), (Symbol(_), Symbol(_)))
                    } else {
                        matches!(a,Fixed(n) if *n>0) && a == b
                    }
                })
        {
            return Err(format!(
                "feedback {key} needs one symbolic growth axis {axis} and matching positive fixed dimensions"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{TensorDimension::Fixed, WorkflowSpec};
    use serde_json::json;

    #[test]
    fn explicit_carries_bind_one_empty_axis_and_fixed_payload_dimensions() {
        let input = |name: &str, shape: serde_json::Value| {
            json!({
                "source":{"kind":"application","name":name}, "role":{"kind":"opaque"},
                "contract":{"dtype":"float32","shape":shape}
            })
        };
        let output = |shape: serde_json::Value| {
            json!({
                "family":{"kind":"materialized"}, "role":"tensor","stage":"pre_adapter",
                "contract":{"dtype":"float32","shape":shape}
            })
        };
        let encode: WorkflowSpec = serde_json::from_value(json!({
            "inputs":{"input_features":input("input_features",json!([1,"frames",8]))},
            "outputs":{"last_hidden_state":output(json!([1,"steps",4]))}
        }))
        .unwrap();
        let mut decode: WorkflowSpec = serde_json::from_value(json!({
            "inputs":{"encoder_hidden_states":input("encoder_hidden_states",json!([1,"steps",4])),
                "input_ids":input("input_ids",json!([1,"tokens"])),
                "history":input("history",json!([1,"past",3]))},
            "outputs":{"history":output(json!([1,"present",3])), "logits":output(json!([1,"tokens",8]))}
        })).unwrap();
        let ports = [("history".to_owned(), 1)].into();
        validate_feedback(&encode, &decode, &ports).unwrap();
        assert!(validate_feedback(&encode, &decode, &BTreeMap::new()).is_err());
        assert!(validate_feedback(&encode, &decode, &[("history".to_owned(), 2)].into()).is_err());
        decode.outputs.get_mut("history").unwrap().contract.shape[2] = Fixed(7);
        assert!(validate_feedback(&encode, &decode, &ports).is_err());
        let mixed = json!({"feedback":{"history":1},"mask":"mask","immutable_group":"a","append_group":"b"});
        assert!(serde_json::from_value::<Epoch>(mixed).is_err());
    }
}
