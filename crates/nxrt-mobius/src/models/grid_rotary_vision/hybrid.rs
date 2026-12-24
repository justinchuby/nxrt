//! A frame-local hybrid of axial attention and gated raster convolution.

use super::{
    AxialRmsNorm, F32, FrameGeometry, GatedVisionMlp, GridRotaryLayout, dim, gather, invalid,
    linear_source, round_source,
};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, Linear, read_parameter, split_last},
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct AxialGroupedAttention {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub query_norm: AxialRmsNorm,
    pub key_norm: AxialRmsNorm,
    pub output: Linear,
}

pub struct SpatialGatedVisionConv {
    pub input: Linear,
    pub weight: Parameter,
    pub output: Linear,
}

pub enum AxialVisionMixer {
    Attention(Box<AxialGroupedAttention>),
    Conv(SpatialGatedVisionConv),
}

pub struct AxialVisionLayer {
    pub operator_norm: AxialRmsNorm,
    pub mixer: AxialVisionMixer,
    pub ffn_norm: AxialRmsNorm,
    pub ffn: GatedVisionMlp,
}

pub struct RasterProjector {
    pub norm: LayerNorm,
    pub projection: Linear,
    pub output: Linear,
    pub activation: Activation,
}

pub struct AxialVisionHybrid {
    pub layout: GridRotaryLayout,
    pub kv_heads: usize,
    pub theta: f32,
    pub dtype: DataType,
    pub patch: Linear,
    pub norm: AxialRmsNorm,
    pub layers: Vec<AxialVisionLayer>,
    pub projector: Option<RasterProjector>,
}

impl AxialVisionHybrid {
    /// One packed image or video, in merge-block order. Validation of the input
    /// raster and attention budget uses `layout.validate_inputs`.
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let l = self.layout;
        let (h, heads, kv, merge) = (
            dim(l.hidden_width)?,
            dim(l.heads)?,
            dim(self.kv_heads)?,
            dim(l.spatial_merge)?,
        );
        let d = h / heads;
        let dtype = self.dtype;
        if h % heads != 0
            || heads % kv != 0
            || d == 0
            || d % 4 != 0
            || merge.checked_mul(merge).is_none()
            || self.theta <= 0.
            || !self.theta.is_finite()
            || self.layers.is_empty()
            || !matches!(dtype, F32 | DataType::BFloat16)
        {
            return Err(invalid(
                "hybrid axial vision requires compatible group/head geometry, finite positive theta and nonempty blocks",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("hybrid_axial_vision");
        let patches = graph.symbol("packed_patches")?;
        let pixels = graph.input("pixel_values", F32, vec![patches, l.patch_width.into()])?;
        let grid = graph.input("grid_thw", DataType::Int64, vec![1.into(), 3.into()])?;
        let mut op = graph.ops();
        let geometry = FrameGeometry::new(&mut op, &grid, merge, d, self.theta, false)?;
        let grids = GridViews::new(&mut op, &grid, merge, h)?;
        let pixels = round_source(&mut op, pixels, dtype)?;
        let x = linear_source(&mut op, &self.patch, pixels, dtype)?;
        let mut x = self.norm.forward_source(&mut op, x, dtype)?;
        for (index, b) in self.layers.iter().enumerate() {
            x = op.with_scope(format!("blocks/{index}"), |op| {
                let y = b.operator_norm.forward_source(op, x.clone(), dtype)?;
                let y = match &b.mixer {
                    AxialVisionMixer::Attention(a) => {
                        a.forward(op, y, &geometry, [heads, kv, d], dtype)?
                    }
                    AxialVisionMixer::Conv(c) => c.forward(op, y, &grids, h, dtype)?,
                };
                let x = op.add(&x, &y)?;
                let x = round_source(op, x, dtype)?;
                let y = b.ffn_norm.forward_source(op, x.clone(), dtype)?;
                let y = b.ffn.forward_source(op, y, dtype)?;
                let x = op.add(&x, &y)?;
                round_source(op, x, dtype)
            })?;
        }
        let pooled = if let Some(p) = &self.projector {
            let merged = h
                .checked_mul(merge)
                .and_then(|width| width.checked_mul(merge))
                .ok_or_else(|| invalid("hybrid axial vision merged width exceeds Int64"))?;
            let y = p.norm.forward(&mut op, x.clone())?;
            let y = round_source(&mut op, y, dtype)?;
            let y = op.reshape_to(&y, &[-1, merged])?;
            let y = linear_source(&mut op, &p.projection, y, dtype)?;
            let y = p.activation.forward(&mut op, y)?;
            let y = round_source(&mut op, y, dtype)?;
            let y = linear_source(&mut op, &p.output, y, dtype)?;
            Some(op.cast(&y, dtype)?)
        } else {
            None
        };
        let x = op.cast(&x, dtype)?;
        graph.output("last_hidden_state", &x)?;
        if let Some(pooled) = pooled {
            graph.output("pooler_output", &pooled)?;
        }
        graph.finish()
    }
}

impl AxialGroupedAttention {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        g: &FrameGeometry,
        [heads, kv, d]: [i64; 3],
        dtype: DataType,
    ) -> Result<Value> {
        let q = linear_source(op, &self.query, x.clone(), dtype)?;
        let k = linear_source(op, &self.key, x.clone(), dtype)?;
        let v = linear_source(op, &self.value, x, dtype)?;
        let split = |op: &mut OpBuilder<'_>, x: &Value, count| -> Result<_> {
            let x = op.onnx("Gather", &[x.into(), (&g.padded_indices).into()], &[])?;
            let x = op.reshape_to(&x, &[0, 0, count, d])?;
            op.transpose(&x, &[0, 2, 1, 3])
        };
        let q = split(op, &q, heads)?;
        let q = self.query_norm.forward_source(op, q, dtype)?;
        let k = split(op, &k, kv)?;
        let k = self.key_norm.forward_source(op, k, dtype)?;
        let v = split(op, &v, kv)?;
        let (k, v) = if heads == kv {
            (k, v)
        } else {
            let repeat = heads / kv;
            let head_ids = op.onnx(
                "Range",
                &[Input::I64(0), Input::I64(heads), Input::I64(1)],
                &[],
            )?;
            let groups = op.onnx("Div", &[(&head_ids).into(), Input::I64(repeat)], &[])?;
            (
                gather(op, &k, (&groups).into(), 1)?,
                gather(op, &v, (&groups).into(), 1)?,
            )
        };
        let attended = g.attend(op, [q, k, v], d, heads * d, dtype)?;
        linear_source(op, &self.output, attended, dtype)
    }
}

struct GridViews {
    block_major: Value,
    raster: Value,
    split_raster: Value,
}

impl GridViews {
    fn new(op: &mut OpBuilder<'_>, grid: &Value, merge: i64, hidden: i64) -> Result<Self> {
        let g = op.reshape_to(grid, &[3])?;
        let mut axis = |i| op.onnx("Gather", &[(&g).into(), Input::Ints(&[i])], &[]);
        let t = axis(0)?;
        let h = axis(1)?;
        let w = axis(2)?;
        let by = op.onnx("Div", &[(&h).into(), Input::I64(merge)], &[])?;
        let bx = op.onnx("Div", &[(&w).into(), Input::I64(merge)], &[])?;
        let concat = |op: &mut OpBuilder<'_>, parts: &[Input<'_>]| {
            op.onnx("Concat", parts, &[("axis", Attribute::Int(0))])
        };
        let block_major = concat(
            op,
            &[
                (&t).into(),
                (&by).into(),
                (&bx).into(),
                Input::Ints(&[merge, merge, hidden]),
            ],
        )?;
        let raster = concat(
            op,
            &[
                (&t).into(),
                Input::Ints(&[hidden]),
                (&h).into(),
                (&w).into(),
            ],
        )?;
        let split_raster = concat(
            op,
            &[
                (&t).into(),
                Input::Ints(&[hidden]),
                (&by).into(),
                Input::Ints(&[merge]),
                (&bx).into(),
                Input::Ints(&[merge]),
            ],
        )?;
        Ok(Self {
            block_major,
            raster,
            split_raster,
        })
    }
}

impl SpatialGatedVisionConv {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        g: &GridViews,
        hidden: i64,
        dtype: DataType,
    ) -> Result<Value> {
        let x = linear_source(op, &self.input, x, dtype)?;
        let fields = split_last(op, &x, &[hidden as usize; 3])?;
        let x = op.mul(&fields[0], &fields[2])?;
        let x = round_source(op, x, dtype)?;
        let x = op.reshape(&x, &g.block_major)?;
        let x = op.transpose(&x, &[0, 5, 1, 3, 2, 4])?;
        let x = op.reshape(&x, &g.raster)?;
        let [c, 1, k1, k2] = self.weight.binding().logical_shape.as_slice() else {
            return Err(invalid(
                "2D gated depthwise weights must have [channels,1,kernel,kernel] dimensions",
            ));
        };
        if *c != hidden as usize || k1 != k2 || *k1 == 0 || k1.is_multiple_of(2) {
            return Err(invalid(
                "gated spatial convolution needs matching channels and an odd square kernel",
            ));
        }
        let pad = (*k1 / 2) as i64;
        let weight = read_parameter(op, &self.weight, F32)?;
        let x = op.onnx(
            "Conv",
            &[(&x).into(), (&weight).into()],
            &[
                ("group", Attribute::Int(hidden)),
                ("pads", Attribute::Ints(vec![pad; 4])),
            ],
        )?;
        let x = round_source(op, x, dtype)?;
        let x = op.reshape(&x, &g.split_raster)?;
        let x = op.transpose(&x, &[0, 2, 4, 3, 5, 1])?;
        let x = op.reshape_to(&x, &[-1, hidden])?;
        let x = op.mul(&fields[1], &x)?;
        let x = round_source(op, x, dtype)?;
        linear_source(op, &self.output, x, dtype)
    }
}
