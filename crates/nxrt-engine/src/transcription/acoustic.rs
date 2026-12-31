//! Single-clip PCM workflows with unpadded CTC logits. The workflow owns
//! the frontend and frame count. The same frame decoder handles encoded media.
use super::{FrameRules, ResolvedVocabulary, TranscriptionLimits, decode_frames};
use crate::application::{ApplicationIo, Input, TensorModel};
use anyhow::{Context, Result, ensure};
use nxrt_metadata::TensorDimension::Fixed;
use nxrt_session::Tensor;
use serde::{Deserialize, Serialize};

pub const ID: &str = "pkg.nxrt.speech.ctc";

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AcousticInterface {
    pub pcm: String,
    pub sample_rate: u32,
    pub logits: String,
    pub tokens: String,
    pub blank_id: u32,
    pub word_marker: Option<String>,
    pub classes: u32,
    pub max_samples: usize,
}
impl AcousticInterface {
    pub(crate) fn read(
        metadata: &nxrt_metadata::InferenceMetadata,
        ports: &ApplicationIo,
    ) -> Result<Self> {
        let ext = metadata
            .extensions
            .get(ID)
            .context("declare a PCM CTC extension")?;
        ensure!(
            ext.version == "1",
            "unsupported PCM CTC version {:?}, select version 1",
            ext.version
        );
        let io: Self = serde_json::from_value(serde_json::to_value(&ext.config)?)
            .context("bind PCM, frame logits, vocabulary and sample limits")?;
        let Some(Input::Tensor {
            port,
            required: true,
            ..
        }) = ports.inputs.get(&io.pcm)
        else {
            anyhow::bail!("bind pcm {:?} to a required tensor", io.pcm)
        };
        ensure!(
            ports.inputs.len() == 1
                && port.dtype == "float32"
                && matches!(
                    port.shape.as_slice(),
                    [Fixed(1), nxrt_metadata::TensorDimension::Symbol(_)]
                ),
            "PCM CTC needs one float32 [1,samples] input with dynamic samples, got {port:?}"
        );
        let out = ports.outputs.get(&io.logits).with_context(|| {
            format!("bind logits {:?} to a declared workflow output", io.logits)
        })?;
        ensure!(
            out.dtype == "float32"
                && matches!(out.shape.as_slice(),[Fixed(1),_,Fixed(n)] if *n==i64::from(io.classes))
                && io.classes > 1
                && io.blank_id < io.classes,
            "supply [1,frames,classes] float32 logits matching {} classes with in-range blank {}, got {out:?}",
            io.classes,
            io.blank_id
        );
        ensure!(
            io.sample_rate > 0
                && io.max_samples > 0
                && !io.tokens.is_empty()
                && io.word_marker.as_ref().is_none_or(|s| !s.is_empty()),
            "choose positive sample_rate and max_samples, a vocabulary path and a nonempty word marker or null"
        );
        ensure!(
            metadata
                .pipeline
                .as_ref()
                .and_then(|p| p.workflow.outputs.get(&io.logits))
                .is_some_and(|o| o.contract.padding.is_empty()),
            "PCM CTC v1 needs unpadded logits, trim the valid prefix inside the workflow"
        );
        Ok(io)
    }

    pub(crate) fn bind(
        self,
        text: &str,
        prepare: impl FnOnce() -> Result<TensorModel>,
    ) -> Result<AcousticModel> {
        let vocabulary = table(text, self.classes)?;
        Ok(AcousticModel {
            io: self,
            model: prepare()?,
            vocabulary,
        })
    }
}

pub(super) fn table(text: &str, classes: u32) -> Result<ResolvedVocabulary> {
    let mut tokens = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let (token, id) = line.rsplit_once(' ').with_context(|| {
            format!("token row {index} needs a token followed by a space and decimal ID")
        })?;
        ensure!(
            index < classes as usize && !token.is_empty() && id.parse::<usize>() == Ok(index),
            "invalid vocabulary row {index} with ID {id:?}, supply one nonempty token per ID in ascending order up to {classes} classes"
        );
        tokens.push(token.to_owned());
    }
    ensure!(
        tokens.len() == classes as usize,
        "expected {classes} vocabulary rows, got {}, install the matching token table",
        tokens.len()
    );
    Ok(ResolvedVocabulary {
        ignored: vec![false; tokens.len()],
        tokens,
    })
}

pub struct AcousticModel {
    model: TensorModel,
    io: AcousticInterface,
    vocabulary: ResolvedVocabulary,
}

impl AcousticModel {
    pub fn interface(&self) -> &AcousticInterface {
        &self.io
    }

    pub fn transcribe(&mut self, pcm: &Tensor, rate: u32) -> Result<String> {
        let io = &self.io;
        ensure!(
            rate == io.sample_rate
                && matches!(pcm.shape.as_slice(),[1,n] if *n>0 && *n<=io.max_samples)
                && pcm
                    .try_as_slice_f32()
                    .is_some_and(|v| v.iter().all(|s| (-1.0..=1.0).contains(s))),
            "supply normalized mono float32 PCM [1,samples] at {} Hz up to {} samples, got {:?} {:?} at {rate} Hz",
            io.sample_rate,
            io.max_samples,
            pcm.dtype,
            pcm.shape
        );
        let output = self
            .model
            .run(&[(&io.pcm, pcm)], &[&io.logits])?
            .pop()
            .context("workflow omitted CTC logits, check emit conditions")?;
        let [1, frames, classes] = output.shape.as_slice() else {
            anyhow::bail!(
                "expected CTC logits [1,frames,classes], got {:?}",
                output.shape
            )
        };
        ensure!(
            *classes == io.classes as usize,
            "CTC logits have {classes} classes, select a matching {}-class graph",
            io.classes
        );
        let limits = TranscriptionLimits::default();
        super::bounded("logit frames", *frames, limits.max_frames)?;
        let data = output
            .try_as_slice_f32()
            .context("provide contiguous float32 CTC logits on the host")?;
        let rules = FrameRules {
            logits: &io.logits,
            time_axis: 1,
            class_axis: 2,
            blank_id: Some(io.blank_id),
            collapse_repeats: true,
            word_delimiter: io.word_marker.as_deref(),
        };
        Ok(decode_frames(
            rules,
            &self.vocabulary,
            &output.shape,
            data,
            *frames,
            limits,
            None,
        )?
        .text)
    }

    pub fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>> {
        let (pcm, rate) = match inputs {
            [("pcm", pcm), ("sample_rate", rate)] | [("sample_rate", rate), ("pcm", pcm)] => {
                (*pcm, *rate)
            }
            _ => anyhow::bail!("supply pcm and sample_rate exactly once"),
        };
        ensure!(
            outputs == ["text"],
            "request the text output as a UTF-8 byte vector"
        );
        ensure!(
            rate.shape == [1] && rate.dtype == nxrt_ir::DataType::Int64,
            "provide sample_rate as a one-element int64 vector"
        );
        let hz = u32::try_from(*rate.to_vec_i64().first().context("missing sample_rate")?)
            .context("provide sample_rate in unsigned 32-bit range")?;
        let text = self.transcribe(pcm, hz)?;
        Ok(vec![Tensor::from_raw(
            nxrt_ir::DataType::Uint8,
            vec![text.len()],
            text.as_bytes(),
        )?])
    }
}
