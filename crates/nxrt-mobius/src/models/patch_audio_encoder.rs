//! Causal waveform patch hierarchy with optional raw convolution histories.
use super::{
    clip::NormWeights,
    patch_token_encoder::{Weights, dim, invalid},
    spatial_conv::parameter,
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    component::{ComponentArtifact, LinearWeights, TensorBinding},
    nn::{Activation, ShortConvActivation, read_parameter},
    state::{ConvHistorySpec, StateNames, emit_causal_conv},
};
use nxrt_ir::DataType;
use std::{collections::BTreeMap, num::NonZeroUsize};

pub struct PatchAudioBlock {
    pub conv: String,
    pub conv_bias: String,
    pub norm: NormWeights,
    pub up: LinearWeights,
    pub down: LinearWeights,
}

pub struct PatchAudioStage {
    pub patch: NonZeroUsize,
    pub width: NonZeroUsize,
    pub projection: LinearWeights,
    pub norm: NormWeights,
    pub blocks: Vec<PatchAudioBlock>,
}

pub struct PatchAudioEncoder {
    pub stages: Vec<PatchAudioStage>,
    pub kernel: NonZeroUsize,
    pub dtype: DataType,
    pub activation: Activation,
    pub epsilon: f32,
    pub norm: NormWeights,
    pub projection: LinearWeights,
    pub output_norm: NormWeights,
    pub tensors: BTreeMap<String, TensorBinding>,
}

impl PatchAudioEncoder {
    fn rounded(
        &self,
        op: &mut OpBuilder<'_>,
        input: Value,
        compute: impl FnOnce(&mut OpBuilder<'_>, Value) -> Result<Value>,
    ) -> Result<Value> {
        let input = op.cast(&input, DataType::Float32)?;
        let output = compute(op, input)?;
        op.cast(&output, self.dtype)
    }

    pub fn build(&self, streaming: bool, limits: Limits) -> Result<ComponentArtifact> {
        if self.stages.is_empty() {
            return Err(invalid("audio patch hierarchy has no stages"));
        }
        if !matches!(self.dtype, DataType::Float32 | DataType::BFloat16) {
            return Err(invalid(format!(
                "audio patch hierarchy supports Float32 or BFloat16, got {:?}",
                self.dtype
            )));
        }
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let samples = graph.symbol("samples")?;
        let samples = graph.input("input_values", self.dtype, vec![batch, samples])?;
        let mut x = graph
            .ops()
            .onnx("Unsqueeze", &[(&samples).into(), Input::Ints(&[-1])], &[])?;
        let w = Weights {
            tensors: &self.tensors,
            epsilon: self.epsilon,
        };
        let mut width = 1;
        for (i, stage) in self.stages.iter().enumerate() {
            let patch_width = dim(stage.patch.get())?
                .checked_mul(width)
                .ok_or_else(|| invalid("waveform patch width exceeds Int64"))?;
            x = graph.ops().with_scope(format!("stage/{i}/patch"), |op| {
                let folded = op.reshape_to(&x, &[0, -1, patch_width])?;
                let projected =
                    self.rounded(op, folded, |op, x| w.linear(op, &stage.projection, x))?;
                self.rounded(op, projected, |op, x| w.norm(op, &stage.norm, x))
            })?;
            width = dim(stage.width.get())?;
            for (j, b) in stage.blocks.iter().enumerate() {
                let name = format!("waveform_conv.{i}.{j}");
                let history = if streaming && self.kernel.get() > 1 {
                    Some(graph.conv_history_input(
                        StateNames {
                            group: &name,
                            input: &format!("past_waveform.{i}.{j}"),
                            output: &format!("present_waveform.{i}.{j}"),
                        },
                        ConvHistorySpec {
                            batch,
                            channels: stage.width,
                            kernel: self.kernel,
                            dilation: NonZeroUsize::MIN,
                            dtype: self.dtype,
                        },
                    )?)
                } else {
                    None
                };
                let (out, next) = graph.ops().with_scope(name, |op| {
                    let input = op.transpose(&x, &[0, 2, 1])?;
                    let kernel =
                        read_parameter(op, &parameter(&self.tensors, &b.conv)?, self.dtype)?;
                    let bias =
                        read_parameter(op, &parameter(&self.tensors, &b.conv_bias)?, self.dtype)?;
                    let (conv, next) = if let Some(history) = &history {
                        let (conv, next) = op.causal_conv(
                            &input,
                            history,
                            &kernel,
                            Some(&bias),
                            ShortConvActivation::None,
                        )?;
                        (conv, Some(next))
                    } else {
                        let (conv, _) = emit_causal_conv(
                            op,
                            &input,
                            &kernel,
                            Some(&bias),
                            None,
                            1,
                            ShortConvActivation::None,
                        )?;
                        (conv, None)
                    };
                    let conv = op.transpose(&conv, &[0, 2, 1])?;
                    let conv = self.rounded(op, conv, |op, x| w.norm(op, &b.norm, x))?;
                    let update = self.rounded(op, conv, |op, x| w.linear(op, &b.up, x))?;
                    let update =
                        self.rounded(op, update, |op, x| self.activation.forward(op, x))?;
                    let update = self.rounded(op, update, |op, x| w.linear(op, &b.down, x))?;
                    Ok((op.add(&x, &update)?, next))
                })?;
                x = out;
                if let (Some(history), Some(next)) = (history, next) {
                    graph.conv_history_output(&history, &next)?;
                }
            }
        }
        let op = &mut graph.ops();
        let x = self.rounded(op, x, |op, x| w.norm(op, &self.norm, x))?;
        let x = self.rounded(op, x, |op, x| w.linear(op, &self.projection, x))?;
        let x = self.rounded(op, x, |op, x| w.norm(op, &self.output_norm, x))?;
        graph.output("last_hidden_state", &x)?;
        graph.finish_component()
    }
}
