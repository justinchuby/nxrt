//! Causal, latent-conditioned video synthesis in NCTHW layout.
use super::{GroupNorm, SpatialContext, flow::slice_axis, invalid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Parameter, Value},
    models::spatial_conv::SpatialProjection,
    nn::{Activation, read_parameter},
};
use nxrt_ir::{Attribute, DataType, TensorData};

pub mod grouped;
pub mod temporal;

fn raster(
    op: &mut OpBuilder<'_>,
    x: &Value,
    [t, h, w]: [i64; 3],
    channels: usize,
) -> Result<Value> {
    let y = op.transpose(x, &[0, 2, 1, 3, 4])?;
    op.reshape_to(
        &y,
        &[
            t,
            i64::try_from(channels).map_err(|_| invalid("video channels overflow"))?,
            h,
            w,
        ],
    )
}
fn volume(
    op: &mut OpBuilder<'_>,
    x: &Value,
    [t, h, w]: [i64; 3],
    channels: usize,
) -> Result<Value> {
    let y = op.reshape_to(
        x,
        &[
            1,
            t,
            i64::try_from(channels).map_err(|_| invalid("video channels overflow"))?,
            h,
            w,
        ],
    )?;
    op.transpose(&y, &[0, 2, 1, 3, 4])
}

pub struct VolumeFilter {
    pub weight: Parameter,
    pub bias: Parameter,
}
impl VolumeFilter {
    fn apply(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        causal: bool,
    ) -> Result<Value> {
        let w = read_parameter(op, &self.weight, ctx.dtype)?;
        let b = read_parameter(op, &self.bias, ctx.dtype)?;
        if !causal {
            return op.onnx("Conv", &[x.into(), (&w).into(), (&b).into()], &[]);
        }
        // Only the temporal boundary repeats. The spatial halo is zero.
        let padded = op.onnx(
            "Pad",
            &[
                x.into(),
                Input::Ints(&[2, 0]),
                Input::Missing,
                Input::Ints(&[2]),
            ],
            &[("mode", Attribute::String(b"edge".to_vec()))],
        )?;
        op.onnx(
            "Conv",
            &[(&padded).into(), (&w).into(), (&b).into()],
            &[("pads", Attribute::Ints(vec![0, 1, 1, 0, 1, 1]))],
        )
    }
}

pub struct SpatialModulation {
    pub norm: GroupNorm,
    pub channels: usize,
    pub scale: VolumeFilter,
    pub offset: VolumeFilter,
}
#[derive(Clone, Copy)]
struct Grid {
    frames: i64,
    height: i64,
    width: i64,
    window: i64,
}

impl SpatialModulation {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        z: &Value,
        g: Grid,
    ) -> Result<Value> {
        // Convolution spans windows, but each normalization has its own
        // statistics. The first window absorbs any leading remainder.
        let groups = (g.frames / g.window).max(1);
        let norm = |op: &mut OpBuilder<'_>, v: &Value| self.norm.forward(op, ctx, v, self.channels);
        let y = if groups == 1 {
            norm(op, x)?
        } else {
            let mut parts = Vec::new();
            let mut start = 0;
            for i in 0..groups {
                let end = g.frames - (groups - 1 - i) * g.window;
                let chunk = slice_axis(op, x, start, end, 2)?;
                parts.push(norm(op, &chunk)?);
                start = end;
            }
            op.onnx(
                "Concat",
                &parts.iter().map(Input::from).collect::<Vec<_>>(),
                &[("axis", Attribute::Int(2))],
            )?
        };
        let scale = self.scale.apply(op, ctx, z, false)?;
        let offset = self.offset.apply(op, ctx, z, false)?;
        let y = op.onnx("Mul", &[(&y).into(), (&scale).into()], &[])?;
        let y = op.onnx("Add", &[(&y).into(), (&offset).into()], &[])?;
        Activation::Silu.forward(op, y)
    }
}

pub struct VolumeResidual {
    pub layers: [(SpatialModulation, VolumeFilter); 2],
    pub shortcut: Option<VolumeFilter>,
}
pub struct VolumeStage {
    pub blocks: Vec<VolumeResidual>,
    pub upsample: Option<SpatialProjection>,
    pub channels: usize,
    pub double_time: bool,
}
pub struct VolumeDecoder {
    pub input: VolumeFilter,
    pub stages: Vec<VolumeStage>,
    pub norm: SpatialModulation,
    pub output: VolumeFilter,
}

fn enlarge(op: &mut OpBuilder<'_>, x: &Value, frames: i64, double_time: bool) -> Result<Value> {
    enlarge_clip(op, x, frames, double_time, frames % 2 == 1)
}
fn enlarge_clip(
    op: &mut OpBuilder<'_>,
    x: &Value,
    frames: i64,
    double_time: bool,
    singleton_first: bool,
) -> Result<Value> {
    let mut y = x.clone();
    if double_time && frames > 1 {
        // Some decoders preserve the first frame even for even-length clips.
        let bytes = usize::try_from(frames)
            .ok()
            .and_then(|n| n.checked_mul(16))
            .ok_or_else(|| invalid("temporal index size overflow"))?;
        op.check_inline_budget(bytes)?;
        let indices = (0..frames)
            .flat_map(|i| [i, i])
            .skip(usize::from(singleton_first))
            .collect::<Vec<_>>();
        y = op.onnx(
            "Gather",
            &[x.into(), Input::Ints(&indices)],
            &[("axis", Attribute::Int(2))],
        )?;
    }
    let scales = TensorData::from_raw(DataType::Float32, vec![2], 2f32.to_le_bytes().repeat(2));
    op.onnx(
        "Resize",
        &[(&y).into(), Input::Missing, Input::Tensor(&scales)],
        &[
            ("axes", Attribute::Ints(vec![3, 4])),
            ("mode", Attribute::String(b"nearest".to_vec())),
            (
                "coordinate_transformation_mode",
                Attribute::String(b"asymmetric".to_vec()),
            ),
            ("nearest_mode", Attribute::String(b"floor".to_vec())),
        ],
    )
}

impl VolumeDecoder {
    /// Decode one fixed clip. Window size is measured in latent frames.
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        latent: &Value,
        extent: [i64; 3],
        window: i64,
    ) -> Result<Value> {
        let [frames, height, width] = extent;
        if window <= 0 || extent.iter().any(|&v| v <= 0) || self.stages.is_empty() {
            return Err(invalid(
                "provide positive video dimensions, window and decoder stages",
            ));
        }
        let mut g = Grid {
            frames,
            height,
            width,
            window,
        };
        let mut z = latent.clone();
        let mut x = self.input.apply(op, ctx, &z, true)?;
        for stage in &self.stages {
            for block in &stage.blocks {
                let skip = match &block.shortcut {
                    Some(p) => p.apply(op, ctx, &x, false)?,
                    None => x.clone(),
                };
                for (norm, conv) in &block.layers {
                    x = norm.forward(op, ctx, &x, &z, g)?;
                    x = conv.apply(op, ctx, &x, true)?;
                }
                x = op.onnx("Add", &[(&x).into(), (&skip).into()], &[])?;
            }
            if let Some(conv) = &stage.upsample {
                let twice = |v: i64| {
                    v.checked_mul(2)
                        .ok_or_else(|| invalid("video dimensions overflow"))
                };
                let h = twice(g.height)?;
                let w = twice(g.width)?;
                let mut t = g.frames;
                if stage.double_time {
                    t = twice(t)? - t % 2;
                    g.window = twice(g.window)?;
                }
                x = enlarge(op, &x, g.frames, stage.double_time)?;
                z = enlarge(op, &z, g.frames, stage.double_time)?;
                g = Grid {
                    frames: t,
                    height: h,
                    width: w,
                    ..g
                };
                let x4 = raster(op, &x, [t, h, w], stage.channels)?;
                let (x4, out) = ctx.conv(op, conv, &x4, stage.channels, 3)?;
                if out != stage.channels {
                    return Err(invalid("video upsampling must preserve channels"));
                }
                x = volume(op, &x4, [t, h, w], out)?;
            }
        }
        let x = self.norm.forward(op, ctx, &x, &z, g)?;
        self.output.apply(op, ctx, &x, true)
    }
}
