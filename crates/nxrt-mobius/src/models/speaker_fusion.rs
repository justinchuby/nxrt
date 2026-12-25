//! Fuse aligned acoustic states with a fixed sinusoidal speaker basis.
use super::patch_token_encoder::{dim, invalid};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module},
    nn::LayerNorm,
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};

pub struct SpeakerFusion {
    pub hidden: usize,
    pub speakers: usize,
    pub frames_per_feature: usize,
    pub threshold: f32,
    pub dtype: DataType,
    pub acoustic_norm: LayerNorm,
    pub speaker_norm: LayerNorm,
}

impl SpeakerFusion {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let hidden = dim(self.hidden)?;
        let speakers = dim(self.speakers)?;
        let factor = dim(self.frames_per_feature)?;
        if hidden % 2 != 0
            || !(0.0..=1.0).contains(&self.threshold)
            || !matches!(self.dtype, DataType::Float32 | DataType::BFloat16)
        {
            return Err(invalid(
                "speaker fusion needs an even positive hidden width, positive speaker count and frame ratio, a threshold in [0, 1], and Float32 or BFloat16 inputs",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let steps = graph.symbol("encoded_frames")?;
        let frames = graph.symbol("diarization_frames")?;
        let states = graph.input(
            "asr_states",
            self.dtype,
            vec![batch, steps, self.hidden.into()],
        )?;
        let logits = graph.input(
            "diarization_logits",
            self.dtype,
            vec![batch, frames, self.speakers.into()],
        )?;
        let op = &mut graph.ops();
        let probs = op.unary("Sigmoid", &logits)?;
        let prefix = op.onnx("Shape", &[(&states).into()], &[("end", Attribute::Int(2))])?;
        let shape = op.onnx(
            "Concat",
            &[(&prefix).into(), Input::Ints(&[factor, speakers])],
            &[("axis", Attribute::Int(0))],
        )?;
        let blocks = op.onnx(
            "Reshape",
            &[(&probs).into(), (&shape).into()],
            &[("allowzero", Attribute::Int(1))],
        )?;
        let means = op.onnx(
            "ReduceMean",
            &[(&blocks).into(), Input::Ints(&[2])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let threshold = op.onnx(
            "Cast",
            &[Input::F32(self.threshold)],
            &[("to", Attribute::Int(self.dtype as i64))],
        )?;
        let active = op.onnx("Greater", &[(&means).into(), (&threshold).into()], &[])?;
        let activity = op.cast(&active, self.dtype)?;
        let activity = self.speaker_norm.forward(op, activity)?;
        let bytes = self
            .speakers
            .checked_mul(self.hidden)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                invalid(
                    "speaker basis size overflows; supply a representable speaker and hidden width",
                )
            })?;
        op.check_inline_budget(bytes)?;
        let decay = -(10000.0f64.ln() / hidden as f64) as f32;
        let basis = (0..self.speakers)
            .flat_map(|speaker| {
                (0..self.hidden).step_by(2).flat_map(move |i| {
                    let (sin, cos) = (speaker as f32 * (i as f32 * decay).exp()).sin_cos();
                    [sin, cos].into_iter().flat_map(f32::to_le_bytes)
                })
            })
            .collect();
        let basis = op.constant(&TensorData::from_raw(
            DataType::Float32,
            vec![self.speakers, self.hidden],
            basis,
        ))?;
        let basis = op.cast(&basis, self.dtype)?;
        let speaker = op.matmul(&activity, &basis)?;
        let asr = self.acoustic_norm.forward(op, states.clone())?;
        let output = op.add(&asr, &speaker)?;
        graph.output("last_hidden_state", &output)?;
        graph.output("asr_last_hidden_state", &states)?;
        graph.output("speaker_logits", &logits)?;
        graph.finish()
    }
}
