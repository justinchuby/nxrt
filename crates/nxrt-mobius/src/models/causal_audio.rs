//! Streaming convolutional downsampler, hybrid causal encoder and connector.
//! Graph state is explicit; PCM analysis and utterance boundaries belong to the task.
use super::{causal_stack::BoundLayers, lfm3::Layer};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::ComponentArtifact,
    functional,
    nn::{self, LayerNorm, Linear, Mlp, RmsNorm},
    state::StateNames,
};
use nxrt_ir::{Attribute, DataType};

pub struct SpatialConv {
    pub weight: Parameter,
    pub bias: Parameter,
    pub channels: usize,
    pub input_channels: usize,
    pub frequency: usize,
    pub kernel: [usize; 2],
    pub stride: usize,
    pub groups: usize,
}

impl SpatialConv {
    fn conv(&self, op: &mut OpBuilder<'_>, x: Value, stride: usize) -> Result<Value> {
        let onnx_int = |field, n| {
            i64::try_from(n).map_err(|_| {
                crate::MobiusError::InvalidArgument(format!(
                    "audio downsample {field}={n} exceeds int64; supply geometry within the ONNX int64 range"
                ))
            })
        };
        let stride = onnx_int("stride", stride)?;
        let groups = onnx_int("groups", self.groups)?;
        let channels = onnx_int("channels", self.channels)?;
        let weight = nn::read_parameter(op, &self.weight, DataType::Float32)?;
        let bias = nn::read_parameter(op, &self.bias, DataType::Float32)?;
        let bias = op.reshape_to(&bias, &[channels])?;
        let (pads_begin, pads_end) = if stride > 1 {
            let frequency_pad = onnx_int("frequency padding", self.kernel[0] / 2)?;
            ([frequency_pad, 0], [frequency_pad, stride - 1])
        } else {
            ([0, 0], [0, 0])
        };
        functional::conv(
            op,
            &x,
            &weight,
            Some(&bias),
            functional::ConvGeometry {
                strides: &[stride; 2],
                dilations: &[1; 2],
                pads_begin: &pads_begin,
                pads_end: &pads_end,
                groups,
            },
        )
    }
}

pub struct Downsample {
    pub spatial: SpatialConv,
    pub pointwise: Option<SpatialConv>,
}

pub struct CausalAudio {
    pub mel_bins: usize,
    pub hidden: usize,
    pub projected: usize,
    pub downsample: Vec<Downsample>,
    pub downsample_output: Linear,
    pub layers: Vec<Layer>,
    pub final_norm: RmsNorm,
    pub connector_norm: LayerNorm,
    pub connector: Mlp,
}

/// Complete executable component and its session-state ports, not a decoder ABI.
pub struct BuiltCausalAudio {
    pub artifact: ComponentArtifact,
    pub mel_bins: usize,
    pub projected_width: usize,
    /// Non-final calls contain a multiple of this many mel frames. The task
    /// holds incomplete groups until more audio or the explicit final flush.
    pub frame_alignment: usize,
}

impl CausalAudio {
    pub fn build(&self, limits: Limits) -> Result<BuiltCausalAudio> {
        let mut graph = GraphBuilder::new(limits);
        let frames = graph.symbol("mel_frames")?;
        let tokens = graph.symbol("audio_tokens")?;
        let mel = graph.input(
            "mel",
            DataType::Float32,
            vec![1.into(), 1.into(), self.mel_bins.into(), frames],
        )?;
        let positions = graph.input("position_ids", DataType::Int64, vec![1.into(), tokens])?;
        let mut downsample_states = Vec::new();
        for (i, stage) in self.downsample.iter().enumerate() {
            let spatial = &stage.spatial;
            let history = spatial.kernel[1]
                .checked_sub(spatial.stride)
                .ok_or_else(|| {
                    crate::MobiusError::InvalidArgument(format!(
                        "audio downsample layer {i} stride {} exceeds temporal kernel {}",
                        spatial.stride, spatial.kernel[1]
                    ))
                })?;
            let state = graph.fixed_model_state(
                StateNames {
                    group: &format!("audio.downsample.{i}"),
                    input: &format!("past_state.{i}.downsample"),
                    output: &format!("present_state.{i}.downsample"),
                },
                i,
                vec![
                    1.into(),
                    spatial.input_channels.into(),
                    spatial.frequency.into(),
                    history.into(),
                ],
            )?;
            downsample_states.push((state, history));
        }
        let layers = BoundLayers::bind(
            &mut graph,
            &self.layers,
            self.hidden,
            self.downsample.len(),
            "audio.encoder",
        )?;
        let mut op = graph.ops();
        let mut x = mel;
        let mut outputs = Vec::new();
        for (stage, (past, history)) in self.downsample.iter().zip(downsample_states) {
            let spatial = &stage.spatial;
            x = op.onnx(
                "Concat",
                &[past.value().into(), (&x).into()],
                &[("axis", Attribute::Int(3))],
            )?;
            let next = op.onnx(
                "Slice",
                &[
                    (&x).into(),
                    Input::Ints(&[-(history as i64)]),
                    Input::Ints(&[if history == 0 { 0 } else { i64::MAX }]),
                    Input::Ints(&[3]),
                ],
                &[],
            )?;
            outputs.push((past, next));
            x = spatial.conv(&mut op, x, spatial.stride)?;
            if let Some(pointwise) = &stage.pointwise {
                x = pointwise.conv(&mut op, x, 1)?;
            }
            x = functional::silu(&mut op, &x)?;
        }
        // The source projection validates channels * frequency. Only the
        // time extent varies between streamed chunks.
        let features = self.downsample_output.input_width() as i64;
        x = op.reshape_to(&x, &[1, features, -1])?;
        x = op.transpose(&x, &[0, 2, 1])?;
        x = self.downsample_output.forward(&mut op, x)?;
        let (encoded, layer_states) = layers.forward(&mut op, x, &positions)?;
        x = encoded;
        x = self.final_norm.forward(&mut op, x)?;
        x = self.connector_norm.forward(&mut op, x)?;
        x = self.connector.forward(&mut op, x)?;
        graph.output("inputs_embeds", &x)?;
        for (past, value) in outputs {
            graph.replace_model_state(&past, value)?;
        }
        for state in layer_states {
            state.bind(&mut graph)?;
        }
        let mut artifact = graph.finish_component()?;
        artifact.cascade_local_state_groups();
        Ok(BuiltCausalAudio {
            artifact,
            mel_bins: self.mel_bins,
            projected_width: self.projected,
            frame_alignment: self.downsample.iter().map(|s| s.spatial.stride).product(),
        })
    }
}
