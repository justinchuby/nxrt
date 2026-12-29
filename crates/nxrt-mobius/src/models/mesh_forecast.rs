//! Conditioned grid → mesh → grid predictor. Geometry is supplied by the checkpoint.
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, Linear},
};
use nxrt_ir::{Attribute as A, DataType, Graph, TensorData};
const F: DataType = DataType::Float32;
pub struct Norm {
    pub projection: Linear,
    pub epsilon: f32,
}
pub struct Mlp(pub Linear, pub Linear);
pub struct Encoder(pub Mlp, pub Norm);
pub enum Receivers {
    Indexed(Parameter),
    // Importer proves receiver[i] == i / 3 for every edge.
    GridTriangles(Linear),
}
pub struct Transfer {
    pub features: Parameter,
    pub senders: Parameter,
    pub receivers: Receivers,
    pub encode: Encoder,
    pub edge: Linear,
    pub sender: Linear,
    pub out: Linear,
    pub norm: Norm,
    pub update: Encoder,
}
pub struct Layer {
    pub pre: Norm,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
    pub post: Norm,
    pub mlp: Mlp,
}
pub struct MeshForecast {
    pub lat: usize,
    pub lon: usize,
    pub nodes: usize,
    pub block: usize,
    pub heads: usize,
    pub grid_channels: usize,
    pub global_channels: usize,
    pub grid_coords: Parameter,
    pub mesh_coords: Parameter,
    pub noise: Linear,
    pub grid: Encoder,
    pub mesh: Encoder,
    pub to_mesh: Transfer,
    pub grid_skip: Encoder,
    pub divisor: Option<f32>,
    pub layers: Vec<Layer>,
    pub norm: Norm,
    pub to_grid: Transfer,
    pub head: Mlp,
    pub shifts: Vec<Option<f32>>,
}
fn cat(op: &mut OpBuilder<'_>, a: &Value, b: &Value, axis: i64) -> Result<Value> {
    op.onnx("Concat", &[a.into(), b.into()], &[("axis", A::Int(axis))])
}
fn slice(op: &mut OpBuilder<'_>, x: &Value, start: i64, end: i64, axis: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            x.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[axis]),
        ],
        &[],
    )
}
fn expand(op: &mut OpBuilder<'_>, v: &Value, batch: &Value, dims: &[i64]) -> Result<Value> {
    let shape = op.onnx(
        "Concat",
        &[batch.into(), Input::Ints(dims)],
        &[("axis", A::Int(0))],
    )?;
    op.onnx("Expand", &[v.into(), (&shape).into()], &[])
}
fn floats(op: &mut OpBuilder<'_>, values: &[f32]) -> Result<Value> {
    op.constant(&TensorData::from_raw(
        F,
        vec![values.len()],
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    ))
}
impl Norm {
    fn run(&self, op: &mut OpBuilder<'_>, x: Value, c: &Value) -> Result<Value> {
        let width = self.projection.output_width() / 2;
        let ones = floats(op, &vec![1.; width])?;
        let y = op.onnx(
            "LayerNormalization",
            &[(&x).into(), (&ones).into()],
            &[("epsilon", A::Float(self.epsilon))],
        )?;
        let s = self.projection.forward(op, c.clone())?;
        let s = op.reshape_to(&s, &[0, 1, -1])?;
        let parts = op.onnx_multi(
            "Split",
            2,
            &[(&s).into(), Input::Ints(&[width as i64, width as i64])],
            &[("axis", A::Int(2))],
        )?;
        let scale = op.add(&parts[0], &ones)?;
        let bias = &parts[1];
        let y = op.mul(&y, &scale)?;
        op.add(&y, bias)
    }
}
impl Mlp {
    fn run(&self, op: &mut OpBuilder<'_>, x: Value, act: Activation) -> Result<Value> {
        let x = self.0.forward(op, x)?;
        let x = act.forward(op, x)?;
        self.1.forward(op, x)
    }
}
impl Encoder {
    fn run(&self, op: &mut OpBuilder<'_>, x: Value, c: &Value) -> Result<Value> {
        let x = self.0.run(op, x, Activation::Silu)?;
        self.1.run(op, x, c)
    }
}
impl Transfer {
    fn run(
        &self,
        op: &mut OpBuilder<'_>,
        src: &Value,
        dst: &Value,
        c: &Value,
        divisor: Option<f32>,
    ) -> Result<Value> {
        let features = op.parameter(&self.features)?;
        let features = op.onnx("Unsqueeze", &[(&features).into(), Input::Ints(&[0])], &[])?;
        let e = self.encode.run(op, features, c)?;
        let edge = self.edge.forward(op, e)?;
        let senders = op.parameter(&self.senders)?;
        let src = self.sender.forward(op, src.clone())?;
        let src = op.onnx(
            "Gather",
            &[(&src).into(), (&senders).into()],
            &[("axis", A::Int(1))],
        )?;
        let mut x = op.add(&edge, &src)?;
        let h = self.out.output_width() as i64;
        if let Receivers::GridTriangles(receiver) = &self.receivers {
            // Broadcast each receiver across its three incident edges.
            let r = receiver.forward(op, dst.clone())?;
            let r = op.reshape_to(&r, &[0, 0, 1, h])?;
            let grouped = op.reshape_to(&x, &[0, -1, 3, h])?;
            let grouped = op.add(&grouped, &r)?;
            x = op.reshape_to(&grouped, &[0, -1, h])?;
        }
        let x = Activation::Silu.forward(op, x)?;
        let x = self.out.forward(op, x)?;
        let x = self.norm.run(op, x, c)?;
        let mut sum = match &self.receivers {
            Receivers::GridTriangles(_) => {
                let grouped = op.reshape_to(&x, &[0, -1, 3, h])?;
                op.onnx(
                    "ReduceSum",
                    &[(&grouped).into(), Input::Ints(&[2])],
                    &[("keepdims", A::Int(0))],
                )?
            }
            Receivers::Indexed(indices) => {
                let receivers = op.parameter(indices)?;
                // Scatter whole [batch,hidden] rows, without expanding one index per feature.
                let rows = op.transpose(&x, &[1, 0, 2])?;
                let indices =
                    op.onnx("Unsqueeze", &[(&receivers).into(), Input::Ints(&[1])], &[])?;
                let shape = op.shape(dst)?;
                let shape = op.onnx("Gather", &[(&shape).into(), Input::Ints(&[1, 0, 2])], &[])?;
                let zeros = op.onnx("ConstantOfShape", &[(&shape).into()], &[])?;
                let sum = op.onnx(
                    "ScatterND",
                    &[(&zeros).into(), (&indices).into(), (&rows).into()],
                    &[("reduction", A::String(b"add".to_vec()))],
                )?;
                op.transpose(&sum, &[1, 0, 2])?
            }
        };
        if let Some(d) = divisor {
            sum = op.onnx("Div", &[(&sum).into(), Input::F32(d)], &[])?;
        }
        let x = cat(op, dst, &sum, 2)?;
        let x = self.update.run(op, x, c)?;
        op.add(dst, &x)
    }
}
impl MeshForecast {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let h = self.grid.0.1.output_width();
        if self.block > (i64::MAX as usize) / 3
            || self.nodes > (i64::MAX as usize) / 2
            || [
                self.lat,
                self.lon,
                self.grid_channels,
                self.global_channels,
                h,
            ]
            .iter()
            .any(|&v| v == 0 || i64::try_from(v).is_err())
            || self.block == 0
            || self.nodes == 0
            || self.heads == 0
            || !h.is_multiple_of(self.heads)
            || self.layers.is_empty()
            || self.shifts.len() != self.head.1.output_width()
        {
            return Err(MobiusError::InvalidArgument(
                "invalid mesh, attention dimensions or forecast channel count".into(),
            ));
        }
        if self.shifts.len() > limits.max_inline_bytes / size_of::<f32>()
            || h.max(self.to_mesh.edge.input_width())
                .max(self.to_grid.edge.input_width())
                > limits.max_inline_bytes / size_of::<f32>()
        {
            return Err(MobiusError::InvalidArgument("forecast normalization or shift tensor exceeds max_inline_bytes, increase the graph budget".into()));
        }
        let inline_limit = limits.max_inline_bytes;
        let mut g = GraphBuilder::new(limits);
        let b = g.symbol("batch")?;
        let grid = g.input(
            "grid_features",
            F,
            vec![
                b,
                self.grid_channels.into(),
                self.lat.into(),
                self.lon.into(),
            ],
        )?;
        let global = g.input("global_features", F, vec![b, self.global_channels.into()])?;
        let noise = g.input("noise", F, vec![b, self.noise.input_width().into()])?;
        let blocks = self.nodes.div_ceil(self.block);
        let mask = g.input(
            "attention_mask",
            DataType::Bool,
            vec![
                blocks.into(),
                1.into(),
                self.block.into(),
                (3 * self.block).into(),
            ],
        )?;
        let (w, n, d, heads, h) = (
            self.block as i64,
            blocks as i64,
            (h / self.heads) as i64,
            self.heads as i64,
            h as i64,
        );
        let op = &mut g.ops();
        let c = self.noise.forward(op, noise)?;
        let batch = op.onnx("Shape", &[(&c).into()], &[("end", A::Int(1))])?;
        let grid = op.reshape_to(&grid, &[0, self.grid_channels as i64, -1])?;
        let grid = op.transpose(&grid, &[0, 2, 1])?;
        let global = op.reshape_to(&global, &[0, 1, -1])?;
        let global = expand(
            op,
            &global,
            &batch,
            &[self.nodes as i64, self.global_channels as i64],
        )?;
        let mut encode = |coords: &Parameter, x: &Value, encoder: &Encoder| -> Result<_> {
            let p = op.parameter(coords)?;
            let shape = coords
                .binding()
                .logical_shape
                .iter()
                .map(|&v| v as i64)
                .collect::<Vec<_>>();
            let p = expand(op, &p, &batch, &shape)?;
            let z = cat(op, &p, x, 2)?;
            encoder.run(op, z, &c)
        };
        let grid = encode(&self.grid_coords, &grid, &self.grid)?;
        let mesh = encode(&self.mesh_coords, &global, &self.mesh)?;
        let mesh = self.to_mesh.run(op, &grid, &mesh, &c, self.divisor)?;
        let skip = self.grid_skip.run(op, grid.clone(), &c)?;
        let grid = op.add(&grid, &skip)?;
        let mut x = op.onnx(
            "Pad",
            &[
                (&mesh).into(),
                Input::Ints(&[0, 0, 0, 0, n * w - self.nodes as i64, 0]),
            ],
            &[],
        )?;
        let mask = expand(op, &mask, &batch, &[n, 1, w, w * 3])?;
        let mask = op.reshape_to(&mask, &[-1, 1, w, w * 3])?;
        // One shared list of adjacent blocks indexes the padded K/V for every layer.
        if blocks > inline_limit / (3 * size_of::<i64>()) {
            return Err(MobiusError::InvalidArgument(
                "mesh neighbor table exceeds max_inline_bytes, increase the graph budget".into(),
            ));
        }
        let adjacent = op.constant(&TensorData::from_raw(
            DataType::Int64,
            vec![blocks * 3],
            (0..n)
                .flat_map(|i| [i, i + 1, i + 2])
                .flat_map(i64::to_le_bytes)
                .collect(),
        ))?;
        for layer in &self.layers {
            let y = layer.pre.run(op, x.clone(), &c)?;
            let mut project = |linear: &Linear, neighbors: bool| -> Result<Value> {
                let z = linear.forward(op, y.clone())?;
                let z = if neighbors {
                    let z = op.reshape_to(&z, &[0, n, w, h])?;
                    let padded = op.onnx(
                        "Pad",
                        &[(&z).into(), Input::Ints(&[0, 1, 0, 0, 0, 1, 0, 0])],
                        &[],
                    )?;
                    op.onnx(
                        "Gather",
                        &[(&padded).into(), (&adjacent).into()],
                        &[("axis", A::Int(1))],
                    )?
                } else {
                    z
                };
                let z = op.reshape_to(&z, &[-1, if neighbors { 3 * w } else { w }, heads, d])?;
                op.transpose(&z, &[0, 2, 1, 3])
            };
            let q = project(&layer.q, false)?;
            let k = project(&layer.k, true)?;
            let v = project(&layer.v, true)?;
            let y = op.onnx(
                "Attention",
                &[(&q).into(), (&k).into(), (&v).into(), (&mask).into()],
                &[],
            )?;
            let y = op.transpose(&y, &[0, 2, 1, 3])?;
            let y = op.reshape_to(&y, &[-1, n * w, h])?;
            let y = layer.out.forward(op, y)?;
            x = op.add(&x, &y)?;
            let y = layer.post.run(op, x.clone(), &c)?;
            let y = layer.mlp.run(op, y, Activation::GeluTanh)?;
            x = op.add(&x, &y)?;
        }
        let x = slice(op, &x, 0, self.nodes as i64, 1)?;
        let mesh = self.norm.run(op, x, &c)?;
        let grid = self.to_grid.run(op, &mesh, &grid, &c, None)?;
        let mut y = self.head.run(op, grid, Activation::Silu)?;
        if self.shifts.iter().any(Option::is_some) {
            let shifts = floats(
                op,
                &self
                    .shifts
                    .iter()
                    .map(|v| v.unwrap_or_default())
                    .collect::<Vec<_>>(),
            )?;
            let gate = op.constant(&TensorData::from_raw(
                DataType::Bool,
                vec![self.shifts.len()],
                self.shifts.iter().map(|v| u8::from(v.is_some())).collect(),
            ))?;
            let shifted = op.sub(&y, &shifts)?;
            let prob = op.onnx("Sigmoid", &[(&shifted).into()], &[])?;
            y = op.onnx("Where", &[(&gate).into(), (&prob).into(), (&y).into()], &[])?;
        }
        let y = op.transpose(&y, &[0, 2, 1])?;
        let y = op.reshape_to(&y, &[0, 0, self.lat as i64, self.lon as i64])?;
        g.output("prediction", &y)?;
        g.finish()
    }
}
