//! Video prediction with per-frame modulation, Plücker conditioning and
//! alternating bidirectional delta and softmax attention.
use super::linear::GatedSpatialConv;
use super::*;
use crate::{
    functional::{SdpaLayout, SdpaOptions, sdpa},
    nn::RmsNorm,
};
mod delta;
pub use delta::Delta;

struct Layout {
    frames: usize,
    spatial: usize,
    width: usize,
    heads: usize,
}
impl Layout {
    fn group(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        op.reshape_to(
            x,
            &[
                0,
                self.frames as i64,
                self.spatial as i64,
                self.width as i64,
            ],
        )
    }
    fn flatten(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        op.reshape_to(x, &[0, -1, self.width as i64])
    }
}
pub struct WorldLayer {
    pub table: Parameter,
    pub delta: Option<Delta>,
    pub qkv: Linear,
    pub norms: [RmsNorm; 2],
    pub gate: Linear,
    pub projection: Linear,
    pub camera: Option<Linear>,
    pub query: Linear,
    pub kv: Linear,
    pub cross_norms: [RmsNorm; 2],
    pub cross_output: Linear,
    pub ff: GatedSpatialConv,
}

pub struct WorldVideo {
    pub batch: usize,
    pub extent: [usize; 3],
    pub patch: [usize; 3],
    pub channels: usize,
    pub camera_channels: usize,
    pub tokens: usize,
    pub caption_channels: usize,
    pub heads: usize,
    pub cross_heads: usize,
    pub input: [Parameter; 2],
    pub camera: [Parameter; 2],
    pub caption: Mlp,
    pub caption_norm: RmsNorm,
    pub time: Mlp,
    pub modulation: Linear,
    pub layers: Vec<WorldLayer>,
    pub output_table: Parameter,
    pub output: Linear,
}

fn attention(
    op: &mut OpBuilder<'_>,
    [q, k, v]: [Value; 3],
    heads: usize,
    mask: Option<&Value>,
) -> Result<Value> {
    let heads = heads as i64;
    sdpa(
        op,
        &q,
        &k,
        &v,
        SdpaOptions {
            layout: SdpaLayout::Packed {
                query_heads: heads,
                kv_heads: heads,
            },
            mask,
            scale: None,
            right_aligned_causal: None,
        },
    )
}
impl WorldLayer {
    fn mix(
        &self,
        op: &mut OpBuilder<'_>,
        layout: &Layout,
        x: &Value,
        rot: &VolumeRotation,
    ) -> Result<Value> {
        let qkv = self.qkv.forward(op, x.clone())?;
        let parts = split_last(op, &qkv, &[layout.width; 3])?;
        let key = if let Some(delta) = &self.delta {
            delta.filter(op, &parts[1], layout)?
        } else {
            parts[1].clone()
        };
        let q = self.norms[0].forward(op, parts[0].clone())?;
        let k = self.norms[1].forward(op, key)?;
        let v = parts[2].clone();
        let y = if let Some(delta) = &self.delta {
            delta.apply(op, layout, x, [q, k, v], rot)?
        } else {
            let q = rot.apply(op, q)?;
            let k = rot.apply(op, k)?;
            // Upstream rounds the softmax branch inputs and output to BF16.
            let round = |op: &mut OpBuilder<'_>, x: &Value| -> Result<Value> {
                let x = op.cast(x, DataType::BFloat16)?;
                op.cast(&x, F)
            };
            let q = round(op, &q)?;
            let k = round(op, &k)?;
            let v = round(op, &v)?;
            let y = attention(op, [q, k, v], layout.heads, None)?;
            round(op, &y)?
        };
        let gate = self.gate.forward(op, x.clone())?;
        let gate = Activation::Silu.forward(op, gate)?;
        let y = op.mul(&y, &gate)?;
        self.projection.forward(op, y)
    }
}

impl WorldVideo {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let b = self.batch;
        let d = self.output.input_width();
        let [f, h, w] = self.extent;
        let bad = || invalid("invalid world video geometry");
        if [
            b,
            d,
            self.channels,
            self.tokens,
            self.caption_channels,
            self.camera_channels,
            self.heads,
            self.cross_heads,
            self.layers.len(),
        ]
        .contains(&0)
            || self.patch[0] != 1
            || !d.is_multiple_of(self.heads)
            || !d.is_multiple_of(self.cross_heads)
            || self
                .extent
                .into_iter()
                .zip(self.patch)
                .any(|(n, p)| n == 0 || p == 0 || !n.is_multiple_of(p) || n / p > 1024)
            || !self.layers.iter().any(|l| l.camera.is_some())
        {
            return Err(bad());
        }
        let extent = [f, h / self.patch[1], w / self.patch[2]];
        let layout = Layout {
            frames: f,
            spatial: extent[1] * extent[2],
            width: d,
            heads: self.heads,
        };
        for dims in [
            [b, f, h, w, d.max(self.channels).max(self.camera_channels)],
            [b, self.tokens, 1, 1, self.caption_channels.max(d)],
            [b, f, self.heads, d / self.heads, d / self.heads],
        ] {
            dims.into_iter()
                .try_fold(4usize, usize::checked_mul)
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or_else(bad)?;
        }
        let mut g = GraphBuilder::new(limits);
        let shape = |c: usize| vec![b.into(), c.into(), f.into(), h.into(), w.into()];
        let sample = g.input("sample", F, shape(self.channels))?;
        let camera = g.input("chunk_plucker", F, shape(self.camera_channels))?;
        let time = g.input("timestep", F, vec![b.into(), f.into()])?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), self.tokens.into(), self.caption_channels.into()],
        )?;
        let mask = g.input(
            "encoder_attention_mask",
            F,
            vec![b.into(), self.tokens.into()],
        )?;
        let op = &mut g.ops();
        let project = |op: &mut OpBuilder<'_>, x, [k, b]: &[Parameter; 2]| {
            video::project(op, x, [k, b], self.patch)
        };
        let x = project(op, sample, &self.input)?;
        let mut x = layout.group(op, &x)?;
        let camera = project(op, camera, &self.camera)?;
        let rot = VolumeRotation::new(
            op,
            b,
            extent,
            rotary::Coordinates::StridedTime(1),
            self.heads,
            d / self.heads,
        )?;
        let mask = unsqueeze(op, &mask, &[1, 2])?;
        let mask = op.cast(&mask, DataType::Bool)?;
        let text = self.caption.forward(op, text)?;
        let text = self.caption_norm.forward(op, text)?;
        let time = op.cast(&time, DataType::Int64)?;
        let time = op.cast(&time, F)?;
        let ([shift, scale], params, _) = patch_time(
            op,
            time,
            None,
            Some(b),
            &self.time,
            &self.modulation,
            &self.output_table,
        )?;
        for layer in &self.layers {
            let [s, a, g, fs, fa, fg] = table(op, &layer.table, &params, d, false)?;
            let group = |op: &mut OpBuilder<'_>, v: &Value| unsqueeze(op, v, &[2]);
            let s = group(op, &s)?;
            let a = group(op, &a)?;
            let gate = group(op, &g)?;
            let y = affine(op, &x, &s, &a, 1e-6)?;
            let y = layout.flatten(op, &y)?;
            let y = layer.mix(op, &layout, &y, &rot)?;
            let y = layout.group(op, &y)?;
            x = residual(op, &x, &gate, y)?;
            let mut flat = layout.flatten(op, &x)?;
            if let Some(proj) = &layer.camera {
                let y = proj.forward(op, camera.clone())?;
                flat = op.add(&flat, &y)?;
            }
            let q = layer.query.forward(op, flat.clone())?;
            let kv = layer.kv.forward(op, text.clone())?;
            let kv = split_last(op, &kv, &[d, d])?;
            let q = layer.cross_norms[0].forward(op, q)?;
            let k = layer.cross_norms[1].forward(op, kv[0].clone())?;
            let y = attention(op, [q, k, kv[1].clone()], self.cross_heads, Some(&mask))?;
            let y = layer.cross_output.forward(op, y)?;
            let y = op.add(&flat, &y)?;
            x = layout.group(op, &y)?;
            let fs = group(op, &fs)?;
            let fa = group(op, &fa)?;
            let fg = group(op, &fg)?;
            let y = affine(op, &x, &fs, &fa, 1e-6)?;
            let y = layout.flatten(op, &y)?;
            let y = layer.ff.apply(op, &y, extent, d)?;
            let y = layout.group(op, &y)?;
            x = residual(op, &x, &fg, y)?;
        }
        let shift = unsqueeze(op, &shift, &[2])?;
        let scale = unsqueeze(op, &scale, &[2])?;
        let x = affine(op, &x, &shift, &scale, 1e-6)?;
        let x = layout.flatten(op, &x)?;
        let y = self.output.forward(op, x)?;
        let y = video::restore(op, y, self.extent, self.patch, self.channels)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
