use super::{DenseImageDescriptors, invalid, normalize};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, OpBuilder, Value},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};

pub struct SparseImageDescriptors {
    pub dense: DenseImageDescriptors,
    pub radius: i64,
    pub border: i64,
    pub threshold: f32,
    pub max_points: Option<i64>,
}

impl SparseImageDescriptors {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let size = self
            .radius
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                invalid("NMS radius must be nonnegative and fit an Int64 pool kernel")
            })?;
        if self.border < 0 || !self.threshold.is_finite() || self.max_points.is_some_and(|n| n < 0)
        {
            return Err(invalid(
                "sparse selection requires a finite threshold and nonnegative border and point cap",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let height = graph.symbol("height")?;
        let width = graph.symbol("width")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![1.into(), 3.into(), height, width],
        )?;
        let op = &mut graph.ops();
        let (score, descriptors) = self.dense.forward(op, &pixels)?;
        let score = suppress(op, &score, size, self.radius)?;
        let cell = self.dense.cell()? as i64;
        let score_hw = spatial_axes(op, &score)?;
        let scores = op.onnx("Squeeze", &[(&score).into(), Input::Ints(&[0, 1])], &[])?;
        let select = op.onnx(
            "Greater",
            &[(&scores).into(), Input::F32(self.threshold)],
            &[],
        )?;
        let coords = op.unary("NonZero", &select)?;
        let coords = op.transpose(&coords, &[1, 0])?;
        // The Transformers extractor scales the already shuffled score extent for border filtering.
        let extent = op.onnx("Mul", &[(&score_hw).into(), Input::I64(cell)], &[])?;
        let end = op.onnx("Sub", &[(&extent).into(), Input::I64(self.border)], &[])?;
        let low = op.onnx(
            "GreaterOrEqual",
            &[(&coords).into(), Input::I64(self.border)],
            &[],
        )?;
        let high = op.onnx("Less", &[(&coords).into(), (&end).into()], &[])?;
        let valid = op.onnx("And", &[(&low).into(), (&high).into()], &[])?;
        let row = gather(op, &valid, Input::I64(0), 1)?;
        let col = gather(op, &valid, Input::I64(1), 1)?;
        let both = op.onnx("And", &[(&row).into(), (&col).into()], &[])?;
        let chosen = op.unary("NonZero", &both)?;
        let chosen = op.onnx("Squeeze", &[(&chosen).into(), Input::Ints(&[0])], &[])?;
        let coords = gather(op, &coords, (&chosen).into(), 0)?;
        let values = op.onnx("GatherND", &[(&scores).into(), (&coords).into()], &[])?;
        let (coords, values) = top_points(op, coords, values, self.max_points)?;
        let coords = gather(op, &coords, Input::Ints(&[1, 0]), 1)?;
        let xy = op.cast(&coords, DataType::Float32)?;
        let wh = gather(op, &score_hw, Input::Ints(&[1, 0]), 0)?;
        let wh = op.cast(&wh, DataType::Float32)?;
        let descriptors = sample(op, &descriptors, &xy, &wh, cell)?;
        let input_hw = spatial_axes(op, &pixels)?;
        let input_wh = gather(op, &input_hw, Input::Ints(&[1, 0]), 0)?;
        let input_wh = op.cast(&input_wh, DataType::Float32)?;
        let xy = op.div(&xy, &input_wh)?;
        let xy = unsqueeze(op, &xy, 0)?;
        let values = unsqueeze(op, &values, 0)?;
        let descriptors = unsqueeze(op, &descriptors, 0)?;
        let mask = op.onnx("Equal", &[(&values).into(), (&values).into()], &[])?;
        let mask = op.cast(&mask, DataType::Int32)?;
        graph.output("keypoints", &xy)?;
        graph.output("scores", &values)?;
        graph.output("descriptors", &descriptors)?;
        graph.output("mask", &mask)?;
        graph.finish()
    }
}

fn gather(op: &mut OpBuilder<'_>, x: &Value, idx: Input<'_>, axis: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[x.into(), idx],
        &[("axis", Attribute::Int(axis))],
    )
}

fn unsqueeze(op: &mut OpBuilder<'_>, x: &Value, axis: i64) -> Result<Value> {
    op.onnx("Unsqueeze", &[x.into(), Input::Ints(&[axis])], &[])
}

fn spatial_axes(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let shape = op.shape(x)?;
    gather(op, &shape, Input::Ints(&[2, 3]), 0)
}

fn suppress(op: &mut OpBuilder<'_>, scores: &Value, size: i64, radius: i64) -> Result<Value> {
    let pool = |op: &mut OpBuilder<'_>, x: &Value| {
        op.onnx(
            "MaxPool",
            &[x.into()],
            &[
                ("kernel_shape", Attribute::Ints(vec![size; 2])),
                ("pads", Attribute::Ints(vec![radius; 4])),
            ],
        )
    };
    let max = pool(op, scores)?;
    let mut keep = op.onnx("Equal", &[scores.into(), (&max).into()], &[])?;
    for _ in 0..2 {
        let marks = op.cast(&keep, DataType::Float32)?;
        let nearby = pool(op, &marks)?;
        let blocked = op.onnx("Greater", &[(&nearby).into(), Input::F32(0.)], &[])?;
        let rest = op.onnx(
            "Where",
            &[(&blocked).into(), Input::F32(0.), scores.into()],
            &[],
        )?;
        let best = pool(op, &rest)?;
        let peak = op.onnx("Equal", &[(&rest).into(), (&best).into()], &[])?;
        let available = op.unary("Not", &blocked)?;
        let chosen = op.onnx("And", &[(&peak).into(), (&available).into()], &[])?;
        keep = op.onnx("Or", &[(&keep).into(), (&chosen).into()], &[])?;
    }
    op.onnx(
        "Where",
        &[(&keep).into(), scores.into(), Input::F32(0.)],
        &[],
    )
}

fn top_points(
    op: &mut OpBuilder<'_>,
    coords: Value,
    scores: Value,
    cap: Option<i64>,
) -> Result<(Value, Value)> {
    let Some(cap) = cap else {
        return Ok((coords, scores));
    };
    let shape = op.shape(&scores)?;
    let n = gather(op, &shape, Input::I64(0), 0)?;
    let cut = op.onnx("Greater", &[(&n).into(), Input::I64(cap)], &[])?;
    let order = op.onnx("Range", &[Input::I64(0), (&n).into(), Input::I64(1)], &[])?;
    let order = op.cast(&order, DataType::Float32)?;
    let order = op.unary("Neg", &order)?;
    let rank = op.onnx(
        "Where",
        &[(&cut).into(), (&scores).into(), (&order).into()],
        &[],
    )?;
    // TopK requires a positive k even when there are no candidates.
    let sentinel = op.constant(&TensorData::from_raw(
        DataType::Float32,
        vec![1],
        f32::NEG_INFINITY.to_le_bytes().to_vec(),
    ))?;
    let rank = op.onnx(
        "Concat",
        &[(&rank).into(), (&sentinel).into()],
        &[("axis", Attribute::Int(0))],
    )?;
    let n = op.onnx("Min", &[(&n).into(), Input::I64(cap)], &[])?;
    let k = op.onnx("Max", &[(&n).into(), Input::I64(1)], &[])?;
    let k = unsqueeze(op, &k, 0)?;
    let ranked = op.onnx_multi("TopK", 2, &[(&rank).into(), (&k).into()], &[])?;
    let n = unsqueeze(op, &n, 0)?;
    let valid = op.onnx(
        "Slice",
        &[(&ranked[1]).into(), Input::Ints(&[0]), (&n).into()],
        &[],
    )?;
    Ok((
        gather(op, &coords, (&valid).into(), 0)?,
        gather(op, &scores, (&valid).into(), 0)?,
    ))
}

fn sample(
    op: &mut OpBuilder<'_>,
    descriptors: &Value,
    xy: &Value,
    wh: &Value,
    cell: i64,
) -> Result<Value> {
    let shift = cell as f32 / 2.;
    let denominator = op.onnx("Sub", &[wh.into(), Input::F32(shift + 0.5)], &[])?;
    let grid = op.onnx("Sub", &[xy.into(), Input::F32(shift - 0.5)], &[])?;
    let grid = op.div(&grid, &denominator)?;
    let grid = op.onnx("Mul", &[(&grid).into(), Input::F32(2.)], &[])?;
    let grid = op.onnx("Sub", &[(&grid).into(), Input::F32(1.)], &[])?;
    let grid = op.onnx("Unsqueeze", &[(&grid).into(), Input::Ints(&[0, 1])], &[])?;
    let y = op.onnx(
        "GridSample",
        &[descriptors.into(), (&grid).into()],
        &[("align_corners", Attribute::Int(1))],
    )?;
    let y = normalize(op, &y)?;
    let y = op.onnx("Squeeze", &[(&y).into(), Input::Ints(&[0, 2])], &[])?;
    op.transpose(&y, &[1, 0])
}
