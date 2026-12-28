//! Spatial and temporal paths share one conditioning sequence per clip.
use super::{ContextBlock, GroupNorm, SpatialContext, TimeEmbedding, invalid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, Linear, ProjectionPair, read_parameter},
};
use nxrt_ir::{Attribute, DataType, TensorData};

pub struct TemporalResidual {
    pub batch: i64,
    pub frames: i64,
    pub norms: [GroupNorm; 2],
    pub kernels: [(Parameter, Parameter); 2],
    pub time: Linear,
    pub mixer: Parameter,
}
fn mix_weight(op: &mut OpBuilder<'_>, p: &Parameter, dtype: DataType) -> Result<Value> {
    let x = read_parameter(op, p, DataType::Float32)?;
    let alpha = op.onnx("Sigmoid", &[(&x).into()], &[])?;
    let weight = op.onnx("Sub", &[Input::F32(1.), (&alpha).into()], &[])?;
    op.cast(&weight, dtype)
}
impl TemporalResidual {
    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        channels: usize,
        time: &Value,
    ) -> Result<Value> {
        let (b, f, c) = (
            self.batch,
            self.frames,
            i64::try_from(channels).map_err(|_| invalid("temporal channel overflow"))?,
        );
        let shape = op.shape(x)?;
        let y = op.reshape_to(x, &[b, f, c, -1])?;
        let mut y = op.transpose(&y, &[0, 2, 1, 3])?;
        // A 3x1x1 kernel never mixes pixels. Collapse HW and view the
        // original kernel as 3x1 so ordinary Conv handles the time axis.
        for (j, (weight, bias)) in self.kernels.iter().enumerate() {
            y = self.norms[j].forward(op, ctx, &y, channels)?;
            y = Activation::Silu.forward(op, y)?;
            let w = read_parameter(op, weight, ctx.dtype)?;
            let w = op.reshape_to(&w, &[c, c, 3, 1])?;
            let bias = read_parameter(op, bias, ctx.dtype)?;
            y = op.onnx(
                "Conv",
                &[(&y).into(), (&w).into(), (&bias).into()],
                &[("pads", Attribute::Ints(vec![1, 0, 1, 0]))],
            )?;
            if j == 0 {
                let t = self.time.forward(op, time.clone())?;
                let t = op.reshape_to(&t, &[b, -1, c, 1])?;
                let t = op.transpose(&t, &[0, 2, 1, 3])?;
                y = op.add(&y, &t)?;
            }
        }
        // The temporal branch already includes the spatial residual.
        let w = mix_weight(op, &self.mixer, ctx.dtype)?;
        let y = op.mul(&y, &w)?;
        let y = op.transpose(&y, &[0, 2, 1, 3])?;
        let y = op.reshape(&y, &shape)?;
        op.add(x, &y)
    }
}

pub struct TemporalBlock {
    pub norm: LayerNorm,
    pub pair: ProjectionPair,
    pub output: Linear,
    pub block: ContextBlock,
}
pub struct TemporalAttention {
    pub batch: i64,
    pub frames: i64,
    pub position: TimeEmbedding,
    pub mixer: Parameter,
    pub layers: Vec<TemporalBlock>,
}
impl TemporalAttention {
    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        spatial: &[ContextBlock],
        mut rows: Value,
        context: &Value,
    ) -> Result<Value> {
        let (b, f) = (self.batch, self.frames);
        if spatial.len() != self.layers.len() || !(1..=65536).contains(&f) || b < 1 {
            return Err(invalid("invalid temporal depth or clip layout"));
        }
        let c = self.position.output.output_width() as i64;
        let bytes = (0..f).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let ids = op.constant(&TensorData::from_raw(
            DataType::Float32,
            vec![f as usize],
            bytes,
        ))?;
        let pos = self.position.forward(op, ids)?;
        let pos = op.reshape_to(&pos, &[1, f, c])?;
        let weight = mix_weight(op, &self.mixer, self.position.dtype)?;
        for (space, time) in spatial.iter().zip(&self.layers) {
            rows = space.clip_attention(op, rows, context, b)?;
            let z = op.reshape_to(&rows, &[b, f, -1, c])?;
            let z = op.transpose(&z, &[0, 2, 1, 3])?;
            let z = op.reshape_to(&z, &[-1, f, c])?;
            let z = op.add(&z, &pos)?;
            let norm = time.norm.forward(op, z.clone())?;
            let (value, gate) = time.pair.forward(op, norm)?;
            let product = Activation::GeluErf.gated(op, gate, value)?;
            let delta = time.output.forward(op, product)?;
            let z = op.add(&z, &delta)?;
            let z = time.block.clip_attention(op, z, context, b)?;
            let z = op.reshape_to(&z, &[b, -1, f, c])?;
            let z = op.transpose(&z, &[0, 2, 1, 3])?;
            let z = op.reshape_to(&z, &[b * f, -1, c])?;
            let delta = op.sub(&z, &rows)?;
            let update = op.mul(&delta, &weight)?;
            rows = op.add(&rows, &update)?;
        }
        Ok(rows)
    }
}
