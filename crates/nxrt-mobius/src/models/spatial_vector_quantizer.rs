//! Pointwise projection followed by normalized nearest-codebook quantization.

use super::codebook::{normalize_rows, squared_row_norms};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Parameter},
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};

const FLOAT: DataType = DataType::Float32;

pub struct SpatialVectorQuantizer {
    pub projection: Parameter,
    pub bias: Parameter,
    pub codebook: Parameter,
    pub commitment: f32,
}

impl SpatialVectorQuantizer {
    /// Quantize NCHW Float32 latents; emit selected vectors, flat NHW ids and a scalar loss.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let projection = self.projection.binding();
        let bias = self.bias.binding();
        let table = self.codebook.binding();
        let invalid = || {
            MobiusError::InvalidArgument(format!(
                "spatial quantizer needs Float32 [width, channels, 1, 1] projection, [width] bias, \
             [codes, width] codebook and finite nonnegative commitment; got shapes {:?}, {:?}, {:?} and commitment {}",
                projection.logical_shape, bias.logical_shape, table.logical_shape, self.commitment
            ))
        };
        let [width, channels, 1, 1] = projection.logical_shape.as_slice() else {
            return Err(invalid());
        };
        let [codes, code_width] = table.logical_shape.as_slice() else {
            return Err(invalid());
        };
        let width_i64 = i64::try_from(*width).map_err(|_| invalid())?;
        if *width == 0
            || *channels == 0
            || *codes == 0
            || width != code_width
            || i64::try_from(*channels).is_err()
            || i64::try_from(*codes).is_err()
            || bias.logical_shape != [*width]
            || [projection, bias, table]
                .iter()
                .any(|b| b.storage_dtype != FLOAT)
            || !self.commitment.is_finite()
            || self.commitment < 0.
        {
            return Err(invalid());
        }

        let mut graph = GraphBuilder::new(limits);
        graph.set_name("spatial_vector_quantizer");
        let batch = graph.symbol("image_batch")?;
        let height = graph.symbol("latent_height")?;
        let width = graph.symbol("latent_width")?;
        let hidden = graph.input(
            "hidden_states",
            FLOAT,
            vec![batch, (*channels).into(), height, width],
        )?;
        let mut op = graph.ops();
        let weight = read_parameter(&mut op, &self.projection, FLOAT)?;
        let bias = read_parameter(&mut op, &self.bias, FLOAT)?;
        let table = read_parameter(&mut op, &self.codebook, FLOAT)?;
        let projected = op.onnx(
            "Conv",
            &[(&hidden).into(), (&weight).into(), (&bias).into()],
            &[],
        )?;
        let projected = op.transpose(&projected, &[0, 2, 3, 1])?;
        let shape = op.shape(&projected)?;
        let rows = op.reshape_to(&projected, &[-1, width_i64])?;
        let rows = normalize_rows(&mut op, &rows)?;
        let table = normalize_rows(&mut op, &table)?;
        let left = squared_row_norms(&mut op, &rows, true)?;
        let right = squared_row_norms(&mut op, &table, false)?;
        let transposed = op.transpose(&table, &[1, 0])?;
        let cross = op.matmul(&rows, &transposed)?;
        let cross = op.onnx("Mul", &[Input::F32(2.), (&cross).into()], &[])?;
        let norms = op.add(&left, &right)?;
        let distances = op.sub(&norms, &cross)?;
        let indices = op.onnx(
            "ArgMin",
            &[(&distances).into()],
            &[
                ("axis", Attribute::Int(1)),
                ("keepdims", Attribute::Int(0)),
                ("select_last_index", Attribute::Int(0)),
            ],
        )?;
        let selected = op.onnx("Gather", &[(&table).into(), (&indices).into()], &[])?;
        let delta = op.sub(&selected, &rows)?;
        let square = op.mul(&delta, &delta)?;
        let mean = op.onnx(
            "ReduceMean",
            &[(&square).into()],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let commitment = op.onnx("Mul", &[Input::F32(self.commitment), (&mean).into()], &[])?;
        let loss = op.add(&mean, &commitment)?;
        // Keep the source's forward rounding of the straight-through expression.
        let rounded = op.add(&rows, &delta)?;
        let spatial = op.onnx("Reshape", &[(&rounded).into(), (&shape).into()], &[])?;
        let features = op.transpose(&spatial, &[0, 3, 1, 2])?;
        graph.output("last_hidden_state", &hidden)?;
        graph.output("quantized_last_hidden_state", &features)?;
        graph.output("image_tokens", &indices)?;
        graph.output("embedding_loss", &loss)?;
        graph.finish()
    }
}
