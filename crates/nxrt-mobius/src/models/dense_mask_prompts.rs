//! Downsample a mask prompt and encode its image grid with learned Fourier frequencies.

use super::{absolute_seq2seq::unsqueeze, fourier_sparse_prompts::encode_fourier};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};

pub struct DenseMaskPrompts {
    pub mask_side: usize,
    pub grid_side: usize,
    pub convolutions: [[Parameter; 2]; 3],
    pub norms: [LayerNorm; 2],
    pub activation: Activation,
    pub image_fourier: Parameter,
}

impl DenseMaskPrompts {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let [dense, positions] = self.embed_inputs(&mut graph, false)?;
        graph.output("dense_embeddings", &dense)?;
        graph.output("image_positions", &positions)?;
        graph.finish()
    }

    pub(super) fn embed_inputs(
        &self,
        graph: &mut GraphBuilder,
        resize: bool,
    ) -> Result<[Value; 2]> {
        let side = self.grid_side;
        let mask_side = i64::try_from(self.mask_side)
            .ok()
            .filter(|_| side > 0 && self.mask_side / 4 == side);
        let Some(mask_side) = mask_side else {
            return Err(MobiusError::InvalidArgument(
                "mask prompt requires a positive mask side whose two stride-two stages produce the configured image grid".into(),
            ));
        };
        let batch = graph.symbol("batch")?;
        let [height, width] = if resize {
            [
                graph.symbol("input_mask_height")?,
                graph.symbol("input_mask_width")?,
            ]
        } else {
            [self.mask_side.into(); 2]
        };
        let mask = graph.input(
            "input_masks",
            DataType::Float32,
            vec![batch, 1.into(), height, width],
        )?;
        let mut op = graph.ops();
        let mut dense = if resize {
            op.onnx(
                "Resize",
                &[
                    (&mask).into(),
                    Input::Missing,
                    Input::Missing,
                    Input::Ints(&[mask_side; 2]),
                ],
                &[
                    ("axes", Attribute::Ints(vec![2, 3])),
                    ("mode", Attribute::String(b"linear".to_vec())),
                    (
                        "coordinate_transformation_mode",
                        Attribute::String(b"half_pixel".to_vec()),
                    ),
                    ("antialias", Attribute::Int(1)),
                    ("exclude_outside", Attribute::Int(1)),
                ],
            )?
        } else {
            mask
        };
        for (conv, norm) in self.convolutions.iter().zip(&self.norms) {
            dense = convolution(&mut op, &dense, conv, 2)?;
            dense = op.transpose(&dense, &[0, 2, 3, 1])?;
            dense = norm.forward(&mut op, dense)?;
            dense = self.activation.forward(&mut op, dense)?;
            dense = op.transpose(&dense, &[0, 3, 1, 2])?;
        }
        let dense = convolution(&mut op, &dense, &self.convolutions[2], 1)?;
        let positions = image_positions(&mut op, side, &self.image_fourier)?;
        Ok([dense, positions])
    }
}

pub(super) fn image_positions(
    op: &mut OpBuilder<'_>,
    side: usize,
    fourier: &Parameter,
) -> Result<Value> {
    let bytes = side
        .checked_mul(side)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| {
            MobiusError::InvalidArgument(
                "image Fourier grid exceeds the inline constant limit; reduce the spatial size"
                    .into(),
            )
        })?;
    op.check_inline_budget(bytes)?;
    let grid = (0..side)
        .flat_map(|y| {
            (0..side).flat_map(move |x| {
                [x, y]
                    .into_iter()
                    .flat_map(move |i| ((i as f32 + 0.5) / side as f32).to_le_bytes())
            })
        })
        .collect();
    let grid = op.constant(&TensorData::from_raw(
        DataType::Float32,
        vec![side, side, 2],
        grid,
    ))?;
    let matrix = read_parameter(op, fourier, DataType::Float32)?;
    let positions = encode_fourier(op, &grid, &matrix)?;
    let positions = op.transpose(&positions, &[2, 0, 1])?;
    unsqueeze(op, &positions, &[0])
}

fn convolution(
    op: &mut OpBuilder<'_>,
    x: &Value,
    [weight, bias]: &[Parameter; 2],
    stride: i64,
) -> Result<Value> {
    let weight = read_parameter(op, weight, DataType::Float32)?;
    let bias = read_parameter(op, bias, DataType::Float32)?;
    op.onnx(
        "Conv",
        &[x.into(), (&weight).into(), (&bias).into()],
        &[("strides", Attribute::Ints(vec![stride, stride]))],
    )
}
