//! Stride-aligned causal mel convolutions with explicit input-history feedback.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, Parameter, Value},
    component::ComponentArtifact,
    functional::{self, ConvGeometry},
    models::grid_rotary_vision::round_source,
    nn::{Activation, read_parameter},
    state::{AudioDownsampleFeedback, AudioDownsampleHistory, StateNames},
};
use nxrt_ir::DataType;

pub struct StreamingMelConvolution {
    pub weight: Parameter,
    pub bias: Parameter,
    pub stride: usize,
}

/// Feed one stream in `[1, mel_bins, chunks, alignment]` layout, where
/// alignment is the product of the convolution strides.
pub fn build_streaming_mel_stem(
    stages: &[StreamingMelConvolution],
    dtype: DataType,
    limits: Limits,
) -> Result<ComponentArtifact> {
    let stem = MelStem::new(stages, dtype)?;
    let mut graph = GraphBuilder::new(limits);
    let features = stem.input(&mut graph, 1)?;
    let (embeddings, feedback) = stem.forward(&mut graph, &features)?;
    graph.output("encoder_inputs_embeds", &embeddings)?;
    bind_mel_feedback(&mut graph, feedback)?;
    graph.finish_component()
}

type MelFeedback = Vec<(AudioDownsampleHistory, AudioDownsampleFeedback)>;

pub(super) struct MelStem<'a> {
    stages: &'a [StreamingMelConvolution],
    dtype: DataType,
    geometry: Vec<[usize; 2]>,
    alignment: usize,
    pub(super) hidden: usize,
}

impl<'a> MelStem<'a> {
    pub(super) fn new(stages: &'a [StreamingMelConvolution], dtype: DataType) -> Result<Self> {
        let invalid = || {
            MobiusError::InvalidArgument(
        "streaming mel stem requires matching [output,input,kernel] weights, positive strides not exceeding their kernels, and Float32 or BFloat16".into(),
    )
        };
        if stages.is_empty() || !matches!(dtype, DataType::Float32 | DataType::BFloat16) {
            return Err(invalid());
        }
        let mut geometry = Vec::with_capacity(stages.len());
        let mut alignment = 1usize;
        let mut last = None;
        for stage in stages {
            let [out, input, kernel] = *stage.weight.binding().logical_shape.as_slice() else {
                return Err(invalid());
            };
            if [out, input, kernel]
                .iter()
                .any(|&v| v == 0 || i64::try_from(v).is_err())
                || last.is_some_and(|width| width != input)
                || stage.bias.binding().logical_shape != [out]
                || !(1..=kernel).contains(&stage.stride)
            {
                return Err(invalid());
            }
            alignment = alignment
                .checked_mul(stage.stride)
                .filter(|&v| i64::try_from(v).is_ok())
                .ok_or_else(invalid)?;
            last = Some(out);
            geometry.push([input, kernel]);
        }
        Ok(Self {
            stages,
            dtype,
            geometry,
            alignment,
            hidden: last.ok_or_else(invalid)?,
        })
    }

    pub(super) fn input(&self, graph: &mut GraphBuilder, frames_per_group: usize) -> Result<Value> {
        let alignment = self.alignment.checked_mul(frames_per_group)
        .filter(|&a| a > 0 && i64::try_from(a).is_ok())
        .ok_or_else(|| MobiusError::InvalidArgument(
            "mel group width must be a positive Int64 product of the total stride and encoder frames per group".into()
        ))?;
        let chunks = graph.symbol("aligned_chunks")?;
        graph.input(
            "input_features",
            self.dtype,
            vec![
                1.into(),
                self.geometry[0][0].into(),
                chunks,
                alignment.into(),
            ],
        )
    }

    pub(super) fn forward(
        &self,
        graph: &mut GraphBuilder,
        features: &Value,
    ) -> Result<(Value, MelFeedback)> {
        let mut histories = Vec::with_capacity(self.stages.len());
        for (i, (stage, &[channels, kernel])) in self.stages.iter().zip(&self.geometry).enumerate()
        {
            let history = graph.audio_downsample_history_input(
                StateNames {
                    group: &format!("mel_history.{i}"),
                    input: &format!("past_state.{i}.convolution"),
                    output: &format!("present_state.{i}.convolution"),
                },
                i,
                channels,
                1,
                kernel,
                stage.stride,
            )?;
            histories.push(history);
        }
        let op = &mut graph.ops();
        let x = op.cast(features, DataType::Float32)?;
        let mut x = op.reshape_to(&x, &[1, self.geometry[0][0] as i64, 1, -1])?;
        let mut successors = Vec::with_capacity(self.stages.len());
        for (i, (stage, history)) in self.stages.iter().zip(&histories).enumerate() {
            let (y, next) = op.with_scope(format!("convolutions/{i}"), |op| {
                let (old_and_new, next) = op.audio_downsample_history(history, &x)?;
                let input = op.onnx("Squeeze", &[(&old_and_new).into(), Input::Ints(&[2])], &[])?;
                let w = read_parameter(op, &stage.weight, DataType::Float32)?;
                let b = read_parameter(op, &stage.bias, DataType::Float32)?;
                let y = functional::conv(
                    op,
                    &input,
                    &w,
                    Some(&b),
                    ConvGeometry {
                        strides: &[stage.stride as i64],
                        dilations: &[1],
                        pads_begin: &[0],
                        pads_end: &[0],
                        groups: 1,
                    },
                )?;
                let y = round_source(op, y, self.dtype)?;
                let y = Activation::GeluErf.forward(op, y)?;
                let y = round_source(op, y, self.dtype)?;
                let y = op.onnx("Unsqueeze", &[(&y).into(), Input::Ints(&[2])], &[])?;
                Ok((y, next))
            })?;
            x = y;
            successors.push(next);
        }
        let x = op.onnx("Squeeze", &[(&x).into(), Input::Ints(&[2])], &[])?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        let x = op.cast(&x, self.dtype)?;
        Ok((x, histories.into_iter().zip(successors).collect()))
    }
}

pub(super) fn bind_mel_feedback(graph: &mut GraphBuilder, feedback: MelFeedback) -> Result<()> {
    for (past, next) in feedback {
        graph.audio_downsample_history_output(&past, &next)?;
    }
    Ok(())
}
