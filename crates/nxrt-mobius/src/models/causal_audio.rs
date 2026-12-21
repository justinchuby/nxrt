//! Streaming convolutional downsampler, hybrid causal encoder and connector.
//! Graph state is explicit; PCM analysis and utterance boundaries belong to the task.
use super::{causal_stack::BoundLayers, lfm3::Layer};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    component::GraphArtifact,
    nn::{self, LayerNorm, Linear, Mlp, RmsNorm},
    state::StateNames,
};
use nxrt_ir::{Attribute, DataType};
use nxrt_metadata::DecoderStateGroup;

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
        let weight = nn::read_parameter(op, &self.weight, DataType::Float32)?;
        let bias = nn::read_parameter(op, &self.bias, DataType::Float32)?;
        let bias = op.reshape_to(&bias, &[self.channels as i64])?;
        op.onnx(
            "Conv",
            &[(&x).into(), (&weight).into(), (&bias).into()],
            &[
                ("group", Attribute::Int(self.groups as i64)),
                ("strides", Attribute::Ints(vec![stride as i64; 2])),
                (
                    "pads",
                    Attribute::Ints(if stride == 1 {
                        vec![0; 4]
                    } else {
                        vec![
                            (self.kernel[0] / 2) as i64,
                            0,
                            (self.kernel[0] / 2) as i64,
                            (stride - 1) as i64,
                        ]
                    }),
                ),
            ],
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
    pub sources: Vec<crate::component::TensorBinding>,
}

/// Complete executable component and its session-state ports, not a decoder ABI.
pub struct BuiltCausalAudio {
    pub artifact: GraphArtifact,
    pub state_groups: Vec<DecoderStateGroup>,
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
            let state = graph.fixed_audio_overlap(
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
            x = op.unary("Swish", &x)?;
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
        let (graph, mut groups) = graph.finish_component()?.into_parts();
        let names: std::collections::BTreeSet<_> = groups.iter().map(|g| g.name.clone()).collect();
        for g in &mut groups {
            g.capabilities.cascade = names.iter().filter(|n| **n != g.name).cloned().collect();
        }
        Ok(BuiltCausalAudio {
            artifact: GraphArtifact {
                graph,
                source_bindings: self.sources.clone(),
            },
            state_groups: groups,
            mel_bins: self.mel_bins,
            projected_width: self.projected,
            frame_alignment: self.downsample.iter().map(|s| s.spatial.stride).product(),
        })
    }
}
