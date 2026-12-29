//! Embed labeled normalized boxes using coordinates, region features, and positions.

use super::absolute_seq2seq::{dimension, unsqueeze};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{LayerNorm, Linear, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};

pub struct BoxPromptEmbedding {
    pub width: usize,
    pub roi_size: usize,
    pub vision_norm: LayerNorm,
    pub direct: Linear,
    pub pooled: [Parameter; 2],
    pub positional: Linear,
    pub labels: Parameter,
}

impl BoxPromptEmbedding {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let count = graph.symbol("boxes")?;
        let h = graph.symbol("height")?;
        let w = graph.symbol("width")?;
        let boxes = graph.input("boxes", DataType::Float32, vec![batch, count, 4.into()])?;
        let labels = graph.input("box_labels", DataType::Int64, vec![batch, count])?;
        let vision = graph.input(
            "vision_features",
            DataType::Float32,
            vec![batch, self.width.into(), h, w],
        )?;
        let embedded = self.forward(&mut graph.ops(), &boxes, &labels, &vision)?;
        graph.output("box_embeddings", &embedded)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        boxes: &Value,
        labels: &Value,
        vision: &Value,
    ) -> Result<Value> {
        let width = i64::try_from(self.width)
            .ok()
            .filter(|w| *w > 0 && w % 4 == 0);
        let roi = i64::try_from(self.roi_size).ok().filter(|&r| r > 0);
        let (Some(width), Some(roi)) = (width, roi) else {
            return Err(MobiusError::InvalidArgument(
                "box prompt embedding requires positive ROI size and channel width divisible by four within Int64".into(),
            ));
        };
        let axis = |op: &mut OpBuilder<'_>, i| {
            op.onnx(
                "Gather",
                &[boxes.into(), Input::I64(i)],
                &[("axis", Attribute::Int(2))],
            )
        };
        let (cx, cy, bw, bh) = (axis(op, 0)?, axis(op, 1)?, axis(op, 2)?, axis(op, 3)?);
        let extent = |op: &mut OpBuilder<'_>, axis: usize| {
            if let Some(n) = op
                .type_info(vision)?
                .and_then(|ty| ty.shape.get(axis)?.as_const())
            {
                return op.literal_value(Input::F32(n as f32));
            }
            let length = dimension(op, vision, axis as i64)?;
            op.cast(&length, DataType::Float32)
        };
        let h = extent(op, 2)?;
        let w = extent(op, 3)?;
        let half_w = op.onnx("Mul", &[(&bw).into(), Input::F32(0.5)], &[])?;
        let half_h = op.onnx("Mul", &[(&bh).into(), Input::F32(0.5)], &[])?;
        let xmin = op.sub(&cx, &half_w)?;
        let xmax = op.add(&cx, &half_w)?;
        let ymin = op.sub(&cy, &half_h)?;
        let ymax = op.add(&cy, &half_h)?;
        let corners = [
            op.mul(&xmin, &w)?,
            op.mul(&ymin, &h)?,
            op.mul(&xmax, &w)?,
            op.mul(&ymax, &h)?,
        ];
        let corners = columns(op, &corners)?;
        let corners = op.reshape_to(&corners, &[-1, 4])?;
        let batch = dimension(op, boxes, 0)?;
        let batch = op.onnx(
            "Range",
            &[Input::I64(0), (&batch).into(), Input::I64(1)],
            &[],
        )?;
        let batch = unsqueeze(op, &batch, &[1])?;
        let leading = op.shape(labels)?;
        let batch = op.onnx("Expand", &[(&batch).into(), (&leading).into()], &[])?;
        let batch = op.reshape_to(&batch, &[-1])?;
        let vision = super::spatial_feature_pyramid::channels_last(op, vision)?;
        let vision = self.vision_norm.forward(op, vision)?;
        let vision = op.transpose(&vision, &[0, 3, 1, 2])?;
        let patches = op.onnx(
            "RoiAlign",
            &[(&vision).into(), (&corners).into(), (&batch).into()],
            &[
                (
                    "coordinate_transformation_mode",
                    Attribute::String(b"output_half_pixel".to_vec()),
                ),
                ("output_height", Attribute::Int(roi)),
                ("output_width", Attribute::Int(roi)),
                ("sampling_ratio", Attribute::Int(0)),
            ],
        )?;
        let kernel = read_parameter(op, &self.pooled[0], DataType::Float32)?;
        let bias = read_parameter(op, &self.pooled[1], DataType::Float32)?;
        let pooled = op.onnx(
            "Conv",
            &[(&patches).into(), (&kernel).into(), (&bias).into()],
            &[],
        )?;
        let shape = op.onnx(
            "Concat",
            &[(&leading).into(), Input::Ints(&[width])],
            &[("axis", Attribute::Int(0))],
        )?;
        let pooled = op.onnx("Reshape", &[(&pooled).into(), (&shape).into()], &[])?;
        let [y, x] = sine_coordinates(op, [&cy, &cx], self.width / 2)?;
        let bh = unsqueeze(op, &bh, &[2])?;
        let bw = unsqueeze(op, &bw, &[2])?;
        let pos = op.onnx(
            "Concat",
            &[(&y).into(), (&x).into(), (&bh).into(), (&bw).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let pos = self.positional.forward(op, pos)?;
        let direct = self.direct.forward(op, boxes.clone())?;
        let label_table = read_parameter(op, &self.labels, DataType::Float32)?;
        let label = op.onnx("Gather", &[(&label_table).into(), labels.into()], &[])?;
        let embedded = op.add(&direct, &pooled)?;
        let embedded = op.add(&embedded, &pos)?;
        let embedded = op.add(&label, &embedded)?;
        Ok(embedded)
    }
}

fn columns(op: &mut OpBuilder<'_>, values: &[Value; 4]) -> Result<Value> {
    let [a, b, c, d] = values;
    let a = unsqueeze(op, a, &[2])?;
    let b = unsqueeze(op, b, &[2])?;
    let c = unsqueeze(op, c, &[2])?;
    let d = unsqueeze(op, d, &[2])?;
    op.onnx(
        "Concat",
        &[(&a).into(), (&b).into(), (&c).into(), (&d).into()],
        &[("axis", Attribute::Int(2))],
    )
}

pub(super) fn sine_coordinates<const N: usize>(
    op: &mut OpBuilder<'_>,
    coordinates: [&Value; N],
    width: usize,
) -> Result<[Value; N]> {
    let bytes = width.checked_mul(5).ok_or_else(|| {
        MobiusError::InvalidArgument(
            "box positions exceed the inline constant limit; reduce position width".into(),
        )
    })?;
    op.check_inline_budget(bytes)?;
    let frequencies = (0..width)
        .flat_map(|i| {
            10_000f32
                .powf((2 * (i / 2)) as f32 / width as f32)
                .to_le_bytes()
        })
        .collect();
    let frequencies = op.constant(&TensorData::from_raw(
        DataType::Float32,
        vec![width],
        frequencies,
    ))?;
    let even = op.constant(&TensorData::from_raw(
        DataType::Bool,
        vec![width],
        (0..width).map(|i| u8::from(i % 2 == 0)).collect(),
    ))?;
    let encode = |op: &mut OpBuilder<'_>, value: &Value| {
        let value = unsqueeze(op, value, &[2])?;
        let phase = op.onnx(
            "Mul",
            &[(&value).into(), Input::F32(std::f32::consts::TAU)],
            &[],
        )?;
        let phase = op.onnx("Div", &[(&phase).into(), (&frequencies).into()], &[])?;
        let sin = op.unary("Sin", &phase)?;
        let cos = op.unary("Cos", &phase)?;
        op.onnx(
            "Where",
            &[(&even).into(), (&sin).into(), (&cos).into()],
            &[],
        )
    };
    let values = coordinates
        .into_iter()
        .map(|x| encode(op, x))
        .collect::<Result<Vec<_>>>()?;
    values.try_into().map_err(|_| {
        MobiusError::InvalidArgument("box coordinate encoding changed the number of axes".into())
    })
}
