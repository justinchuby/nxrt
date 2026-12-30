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
#[serde(deny_unknown_fields)]
pub struct Epoch {
    pub immutable_group: String,
    pub append_group: String,
    pub mask: String,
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
        if self.decode_program != "decode"
            || self.epoch.immutable_group != "audio"
            || self.epoch.append_group != "text"
            || self.epoch.mask != "output_attention_mask"
        {
            return Err("invalid paired speech workflow or state bindings".into());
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
        for (program, input, name, dtype, tail) in [
            (
                encode,
                true,
                "input_features",
                "bfloat16",
                Some(self.frontend.feature_size),
            ),
            (encode, true, "attention_mask", "bool", None),
            (encode, false, &self.epoch.mask, "int32", None),
            (
                encode,
                false,
                "word_timestamp_logits",
                "float32",
                Some(self.alignment.classes),
            ),
            (encode, false, "word_boundary_logits", "float32", Some(2)),
            (decode, true, &self.epoch.mask, "int32", None),
            (decode, true, "input_ids", "int64", None),
            (decode, true, "position_ids", "int64", None),
            (decode, false, "logits", "bfloat16", Some(classes)),
        ] {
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
        if !encode.components.contains_key(&self.alignment.component) {
            return Err("alignment component missing from the speech program".into());
        }
        let audio = &self.epoch.immutable_group;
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
            .get(&self.epoch.append_group)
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
