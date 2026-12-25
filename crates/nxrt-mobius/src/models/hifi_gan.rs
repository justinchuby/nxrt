//! Mel-to-waveform convolutional generator with parallel residual branches.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Parameter, Value},
    models::audio_convolution::{AudioConvolution, is_original_float},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};

const FLOAT: DataType = DataType::Float32;

pub struct VocoderResidualPair {
    pub dilated: AudioConvolution,
    pub plain: AudioConvolution,
    pub dilation: usize,
}

pub struct VocoderUpsample {
    pub convolution: AudioConvolution,
    pub stride: usize,
    /// Apply every branch to the same upsampled input, then average the results.
    pub branches: Vec<Vec<VocoderResidualPair>>,
}

pub struct HifiGanVocoder {
    pub normalization: Option<VocoderNormalization>,
    pub input: AudioConvolution,
    pub upsample: Vec<VocoderUpsample>,
    pub output: AudioConvolution,
    pub residual_slope: f32,
}

pub struct VocoderNormalization {
    pub mean: Parameter,
    pub scale: Parameter,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VocoderGeometry {
    pub mel_bins: usize,
    pub samples_per_frame: usize,
    pub sample_offset: usize,
}

impl VocoderGeometry {
    pub fn samples(self, frames: usize) -> Option<usize> {
        frames
            .checked_mul(self.samples_per_frame)
            .and_then(|n| n.checked_add(self.sample_offset))
            .filter(|&n| frames > 0 && i64::try_from(n).is_ok())
    }

    fn append(&mut self, stride: usize, tail: usize) -> Result<()> {
        let overflow = || invalid("upsampling sample count exceeds ONNX Int64");
        self.samples_per_frame = self
            .samples_per_frame
            .checked_mul(stride)
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(overflow)?;
        self.sample_offset = self
            .sample_offset
            .checked_mul(stride)
            .and_then(|n| n.checked_add(tail))
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(overflow)?;
        self.samples(1).ok_or_else(overflow)?;
        Ok(())
    }
}

fn invalid(reason: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "mel vocoder: {reason}; supply the original dense convolutional generator weights"
    ))
}

impl HifiGanVocoder {
    /// `spectrogram` is `[batch, frames, mel_bins]`; `waveform` is `[batch, samples]`.
    pub fn build(&self, limits: Limits) -> Result<(Graph, VocoderGeometry)> {
        if self.upsample.is_empty() || !self.residual_slope.is_finite() {
            return Err(invalid(
                "at least one upsampling stage and a finite activation slope are required",
            ));
        }
        let (mel_bins, mut channels, _) = self.input.dimensions(false)?;
        let mut geometry = VocoderGeometry {
            mel_bins,
            samples_per_frame: 1,
            sample_offset: 0,
        };
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("mel_vocoder");
        let batch = graph.symbol("audio_batch")?;
        let frames = graph.symbol("mel_frames")?;
        let mel = graph.input("spectrogram", FLOAT, vec![batch, frames, mel_bins.into()])?;
        let mut op = graph.ops();
        let mel = if let Some(VocoderNormalization { mean, scale }) = &self.normalization {
            if !is_original_float(mean, &[mel_bins]) || !is_original_float(scale, &[mel_bins]) {
                return Err(invalid(format!(
                    "mel mean and scale must be Float32 vectors of width {mel_bins}"
                )));
            }
            let mean = read_parameter(&mut op, mean, FLOAT)?;
            let scale = read_parameter(&mut op, scale, FLOAT)?;
            let centered = op.sub(&mel, &mean)?;
            op.div(&centered, &scale)?
        } else {
            mel
        };
        let mel = op.transpose(&mel, &[0, 2, 1])?;
        let mut x = self
            .input
            .same_length(&mut op, &mel, [mel_bins, channels], 1)?;
        for (i, stage) in self.upsample.iter().enumerate() {
            (x, channels) = op.with_scope(format!("upsample/{i}"), |op| {
                stage.forward(op, &x, channels, self.residual_slope, &mut geometry)
            })?;
        }
        // The source final activation uses PyTorch's default slope, not the
        // upsampling and residual branches' configurable slope.
        let x = leaky_relu(&mut op, &x, 0.01)?;
        let x = self.output.same_length(&mut op, &x, [channels, 1], 1)?;
        let x = op.unary("Tanh", &x)?;
        let waveform = op.onnx("Squeeze", &[(&x).into(), Input::Ints(&[1])], &[])?;
        graph.output("waveform", &waveform)?;
        Ok((graph.finish()?, geometry))
    }
}

fn leaky_relu(op: &mut OpBuilder<'_>, value: &Value, slope: f32) -> Result<Value> {
    op.onnx(
        "LeakyRelu",
        &[value.into()],
        &[("alpha", Attribute::Float(slope))],
    )
}

impl VocoderUpsample {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        channels: usize,
        slope: f32,
        geometry: &mut VocoderGeometry,
    ) -> Result<(Value, usize)> {
        let (input, output, kernel) = self.convolution.dimensions(true)?;
        if input != channels || self.stride == 0 || self.stride > kernel {
            return Err(invalid(format!(
                "upsampler {:?} needs {channels} input channels and 0 < stride <= kernel; got {input} channels, stride {}, kernel {kernel}",
                self.convolution.weight.binding().name,
                self.stride
            )));
        }
        let difference = kernel - self.stride;
        geometry.append(self.stride, difference % 2)?;
        let x = leaky_relu(op, x, slope)?;
        let upsampled = self
            .convolution
            .transpose(op, &x, self.stride, difference / 2, 0)?;
        let (first, rest) = self
            .branches
            .split_first()
            .ok_or_else(|| invalid("missing residual branches"))?;
        let branch = |op: &mut OpBuilder<'_>, i, pairs: &[VocoderResidualPair]| {
            op.with_scope(format!("branch/{i}"), |op| {
                let mut x = upsampled.clone();
                for pair in pairs {
                    let y = leaky_relu(op, &x, slope)?;
                    let y = pair
                        .dilated
                        .same_length(op, &y, [output; 2], pair.dilation)?;
                    let y = leaky_relu(op, &y, slope)?;
                    let y = pair.plain.same_length(op, &y, [output; 2], 1)?;
                    x = op.add(&x, &y)?;
                }
                Ok(x)
            })
        };
        let mut sum = branch(op, 0, first)?;
        for (i, pairs) in rest.iter().enumerate() {
            let x = branch(op, i + 1, pairs)?;
            sum = op.add(&sum, &x)?;
        }
        let averaged = op.onnx(
            "Div",
            &[(&sum).into(), Input::F32(self.branches.len() as f32)],
            &[],
        )?;
        Ok((averaged, output))
    }
}
