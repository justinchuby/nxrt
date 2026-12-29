//! Pooled encoder time steps with a learned return to the stem frame rate.

use super::{DTYPE, PositionEmbedding, WaveformGeometry, WaveformTransformerEncoder, invalid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    component::LinearWeights,
    models::absolute_seq2seq::{dimension, unsqueeze},
};
use nxrt_ir::{Attribute, DataType};
use std::num::NonZeroUsize;

pub struct TemporalSqueeze {
    pub factor: NonZeroUsize,
    pub upsample: LinearWeights,
}

impl TemporalSqueeze {
    pub(super) fn set_minimum(&self, geometry: &mut WaveformGeometry) -> Result<()> {
        geometry.encoder_min = (self.factor.get() - 1)
            .checked_mul(geometry.stride)
            .and_then(|n| n.checked_add(geometry.receptive_field))
            .filter(|&n| i64::try_from(n).is_ok())
            .ok_or_else(|| {
                invalid("minimum samples for the complete squeeze window exceed ONNX Int64")
            })?;
        Ok(())
    }

    pub(super) fn encode_input(
        &self,
        encoder: &WaveformTransformerEncoder,
        op: &mut OpBuilder<'_>,
        frames: &Value,
        visible: Option<&Value>,
        width: usize,
    ) -> Result<(Value, Option<Value>)> {
        let PositionEmbedding::WeightNormalized(position) = &encoder.position else {
            return Err(invalid(
                "temporal squeeze requires a strided weight-normalized position convolution",
            ));
        };
        let stride = i64::try_from(self.factor.get())
            .map_err(|_| invalid("squeeze factor exceeds ONNX Int64"))?;
        let channels_first = op.transpose(frames, &[0, 2, 1])?;
        let pos =
            encoder.weight_normalized_position(op, &channels_first, width, position, stride)?;
        let attrs = [
            ("kernel_shape", Attribute::Ints(vec![stride])),
            ("strides", Attribute::Ints(vec![stride])),
        ];
        let pooled = op.onnx("AveragePool", &[(&channels_first).into()], &attrs)?;
        let pooled = op.transpose(&pooled, &[0, 2, 1])?;
        // A padded strided positional convolution can produce one more row
        // than full-window pooling, never fewer.
        let pos = prefix_for(op, &pos, &pooled)?;
        let x = op.add(&pooled, &pos)?;
        let visible = visible
            .map(|mask| {
                let mask = op.cast(mask, DTYPE)?;
                let mask = unsqueeze(op, &mask, &[1])?;
                let mask = op.onnx("MaxPool", &[(&mask).into()], &attrs)?;
                let mask = op.onnx("Squeeze", &[(&mask).into(), Input::Ints(&[1])], &[])?;
                op.cast(&mask, DataType::Bool)
            })
            .transpose()?;
        Ok((x, visible))
    }

    pub(super) fn restore(
        &self,
        encoder: &WaveformTransformerEncoder,
        op: &mut OpBuilder<'_>,
        hidden: Value,
        original_frames: &Value,
        width: usize,
    ) -> Result<Value> {
        let upsample = encoder.linear(&self.upsample)?;
        if upsample.input_width() != width
            || width.checked_mul(self.factor.get()) != Some(upsample.output_width())
        {
            return Err(invalid(format!(
                "squeeze upsample affine must project {width} channels to that width times {}",
                self.factor
            )));
        }
        let projected = upsample.forward(op, hidden)?;
        let projected = encoder.stem_activation.forward(op, projected)?;
        if self.factor.get() == 1 {
            return Ok(projected);
        }
        let expanded = op.reshape_to(&projected, &[0, -1, width as i64])?;
        let length = dimension(op, &expanded, 1)?;
        let original_length = dimension(op, original_frames, 1)?;
        let tail = op.sub(&original_length, &length)?;
        let tail = unsqueeze(op, &tail, &[0])?;
        let pads = op.onnx(
            "Concat",
            &[Input::Ints(&[0]), (&tail).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        op.onnx(
            "Pad",
            &[
                (&expanded).into(),
                (&pads).into(),
                Input::Missing,
                Input::Ints(&[1]),
            ],
            &[],
        )
    }
}

pub(super) fn prefix_for(op: &mut OpBuilder<'_>, value: &Value, other: &Value) -> Result<Value> {
    let length = dimension(op, other, 1)?;
    let end = unsqueeze(op, &length, &[0])?;
    op.onnx(
        "Slice",
        &[
            value.into(),
            Input::Ints(&[0]),
            (&end).into(),
            Input::Ints(&[1]),
        ],
        &[],
    )
}
