//! Dilated time-delay network and sample statistics over a waveform encoder.

use super::{DTYPE, WaveformGeometry, WaveformTransformerEncoder, invalid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    component::LinearWeights,
    functional::{ConvGeometry, conv},
    models::absolute_seq2seq::{dimension, unsqueeze},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType};

pub struct TdnnLayer {
    /// Original affine storage `[output, kernel * input]`, tap-major.
    pub weight: String,
    pub bias: String,
    pub kernel_size: usize,
    pub dilation: usize,
}

pub struct XVectorHead {
    pub projector: LinearWeights,
    pub tdnn: Vec<TdnnLayer>,
    pub embedding: LinearWeights,
    pub classifier: LinearWeights,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct XVectorSampleRequirements {
    /// Minimum padded tensor width to produce two physical TDNN rows.
    pub total_samples: usize,
    /// Minimum visible prefix for the source's masked two-row statistics.
    pub valid_samples: usize,
}

impl XVectorHead {
    fn frame_trims(&self) -> Result<(usize, usize)> {
        if self.tdnn.is_empty() {
            return Err(invalid("XVector requires at least one TDNN layer"));
        }
        let overflow = || invalid("XVector TDNN frame reduction exceeds ONNX Int64");
        let mut physical = 0usize;
        let mut pooled = 0usize;
        for layer in &self.tdnn {
            let taps = layer.kernel_size.checked_sub(1).ok_or_else(|| {
                invalid(format!(
                    "TDNN {:?} requires a positive kernel",
                    layer.weight
                ))
            })?;
            if layer.dilation == 0 || i64::try_from(layer.dilation).is_err() {
                return Err(invalid(format!(
                    "TDNN {:?} dilation {} must be positive and fit ONNX Int64",
                    layer.weight, layer.dilation,
                )));
            }
            physical = taps
                .checked_mul(layer.dilation)
                .and_then(|n| physical.checked_add(n))
                .filter(|&n| i64::try_from(n).is_ok())
                .ok_or_else(overflow)?;
            pooled = pooled.checked_add(taps).ok_or_else(overflow)?;
        }
        Ok((physical, pooled))
    }

    pub fn sample_requirements(
        &self,
        geometry: WaveformGeometry,
    ) -> Result<XVectorSampleRequirements> {
        let (physical, pooled) = self.frame_trims()?;
        let samples = |trim: usize| {
            trim.checked_add(1)
                .and_then(|n| n.checked_mul(geometry.stride()))
                .and_then(|n| n.checked_add(geometry.receptive_field()))
                .filter(|&n| i64::try_from(n).is_ok())
                .ok_or_else(|| invalid("minimum XVector sample count exceeds ONNX Int64"))
        };
        Ok(XVectorSampleRequirements {
            total_samples: samples(physical)?,
            valid_samples: samples(pooled)?,
        })
    }

    pub(super) fn forward(
        &self,
        encoder: &WaveformTransformerEncoder,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        visible: Option<&Value>,
    ) -> Result<(Value, Value)> {
        let (_, pool_trim) = self.frame_trims()?;
        let projector = encoder.linear(&self.projector)?;
        let mut channels = projector.output_width();
        let hidden = projector.forward(op, hidden)?;
        let mut signal = op.transpose(&hidden, &[0, 2, 1])?;
        for layer in &self.tdnn {
            let weight = encoder.parameter(&layer.weight, None)?;
            let shape = &weight.binding().logical_shape;
            let [out, flattened] = shape.as_slice() else {
                return Err(invalid(format!(
                    "TDNN {:?} must be a rank-two affine, got {shape:?}",
                    layer.weight
                )));
            };
            let out = *out;
            if out == 0
                || i64::try_from(out).is_err()
                || i64::try_from(channels).is_err()
                || channels.checked_mul(layer.kernel_size) != Some(*flattened)
                || i64::try_from(*flattened).is_err()
            {
                return Err(invalid(format!(
                    "TDNN {:?} requires positive output rows and {} taps of {channels} channels; got {shape:?}",
                    layer.weight, layer.kernel_size
                )));
            }
            let weight = read_parameter(op, &weight, DTYPE)?;
            let weight = op.reshape_to(
                &weight,
                &[out as i64, layer.kernel_size as i64, channels as i64],
            )?;
            let weight = op.transpose(&weight, &[0, 2, 1])?;
            let bias = read_parameter(op, &encoder.parameter(&layer.bias, Some(&[out]))?, DTYPE)?;
            signal = conv(
                op,
                &signal,
                &weight,
                Some(&bias),
                ConvGeometry {
                    strides: &[1],
                    dilations: &[layer.dilation as i64],
                    pads_begin: &[0],
                    pads_end: &[0],
                    groups: 1,
                },
            )?;
            signal = op.unary("Relu", &signal)?;
            channels = out;
        }
        let rows = op.transpose(&signal, &[0, 2, 1])?;
        let statistics = pool(op, &rows, visible, pool_trim as i64)?;
        let embedding = encoder.linear(&self.embedding)?.forward(op, statistics)?;
        let logits = encoder
            .linear(&self.classifier)?
            .forward(op, embedding.clone())?;
        Ok((logits, embedding))
    }
}

fn pool(op: &mut OpBuilder<'_>, rows: &Value, visible: Option<&Value>, trim: i64) -> Result<Value> {
    let length = dimension(op, rows, 1)?;
    let (keep, count) = if let Some(visible) = visible {
        let visible = op.cast(visible, DataType::Int64)?;
        let valid = op.onnx("ReduceSum", &[(&visible).into(), Input::Ints(&[1])], &[])?;
        // The source's statistics length subtracts bare kernels, not dilated
        // extents. Python slicing clips this prefix at the physical row count.
        let valid = op.onnx("Sub", &[(&valid).into(), Input::I64(trim)], &[])?;
        let positions = op.onnx(
            "Range",
            &[Input::I64(0), (&length).into(), Input::I64(1)],
            &[],
        )?;
        let keep = op.onnx("Less", &[(&positions).into(), (&valid).into()], &[])?;
        let counts = op.cast(&keep, DataType::Int64)?;
        let count = op.onnx("ReduceSum", &[(&counts).into(), Input::Ints(&[1])], &[])?;
        (Some(unsqueeze(op, &keep, &[2])?), count)
    } else {
        (None, length)
    };
    let count = op.cast(&count, DTYPE)?;
    let summed = sum_rows(op, rows, keep.as_ref())?;
    let mean = op.div(&summed, &count)?;
    let centered = unsqueeze(op, &mean, &[1])?;
    let diff = op.sub(rows, &centered)?;
    let squared = op.mul(&diff, &diff)?;
    let summed = sum_rows(op, &squared, keep.as_ref())?;
    let correction = op.onnx("Sub", &[(&count).into(), Input::F32(1.)], &[])?;
    let variance = op.div(&summed, &correction)?;
    let std = op.unary("Sqrt", &variance)?;
    op.onnx(
        "Concat",
        &[(&mean).into(), (&std).into()],
        &[("axis", Attribute::Int(1))],
    )
}

fn sum_rows(op: &mut OpBuilder<'_>, rows: &Value, keep: Option<&Value>) -> Result<Value> {
    let selected = keep
        .map(|mask| op.onnx("Where", &[mask.into(), rows.into(), Input::F32(0.)], &[]))
        .transpose()?;
    op.onnx(
        "ReduceSum",
        &[selected.as_ref().unwrap_or(rows).into(), Input::Ints(&[1])],
        &[("keepdims", Attribute::Int(0))],
    )
}
