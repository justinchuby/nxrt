//! Refine learned object queries and reference boxes against one spatial map.

use super::{
    absolute_seq2seq::{dimension, prompt_bias, unsqueeze},
    box_prompt_embedding::sine_coordinates,
    spatial_prompt_encoder::PromptAttention,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, Linear, Mlp, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

pub struct SpatialQueryLayer {
    pub self_attention: PromptAttention,
    pub prompt_attention: PromptAttention,
    pub vision_attention: PromptAttention,
    pub norms: [LayerNorm; 4],
    pub mlp: Mlp,
}

pub struct SpatialQueryDecoder {
    pub width: NonZeroUsize,
    pub heads: NonZeroUsize,
    pub queries: NonZeroUsize,
    pub query_embed: Parameter,
    pub references: Parameter,
    pub presence: Parameter,
    pub query_position: Mlp,
    pub box_bias: [Mlp; 2],
    pub layers: Vec<SpatialQueryLayer>,
    pub output_norm: LayerNorm,
    pub box_head: [Linear; 3],
    pub presence_norm: LayerNorm,
    pub presence_head: [Linear; 3],
}

fn invalid(detail: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!("spatial query decoder: {detail}"))
}

pub(super) struct QueryOutputs {
    pub hidden: Value,
    pub references: Option<Value>,
    pub presence: Value,
    pub boxes: Value,
}

impl SpatialQueryDecoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let width = self.width.get();
        let mut graph = GraphBuilder::new(limits);
        let batch = graph.symbol("batch")?;
        let height = graph.symbol("height")?;
        let spatial_width = graph.symbol("width")?;
        let tokens = graph.symbol("prompt_rows")?;
        let dims = vec![batch, height, spatial_width, width.into()];
        let image = graph.input("vision_features", DataType::Float32, dims.clone())?;
        let pos = graph.input("vision_positions", DataType::Float32, dims)?;
        let prompt = graph.input(
            "prompt_features",
            DataType::Float32,
            vec![batch, tokens, width.into()],
        )?;
        let mask = graph.input("prompt_mask", DataType::Bool, vec![batch, tokens])?;
        let out = self.forward(&mut graph.ops(), (&image, None), &pos, &prompt, &mask, true)?;
        graph.output("intermediate_hidden_states", &out.hidden)?;
        graph.output(
            "reference_boxes",
            &out.references
                .ok_or_else(|| invalid("missing query history"))?,
        )?;
        graph.output("presence_logits", &out.presence)?;
        graph.output("pred_boxes", &out.boxes)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        (image, rows): (&Value, Option<&Value>),
        pos: &Value,
        prompt: &Value,
        mask: &Value,
        history: bool,
    ) -> Result<QueryOutputs> {
        let width = self.width.get();
        let heads = self.heads.get();
        if !width.is_multiple_of(4) || !width.is_multiple_of(heads) || self.layers.is_empty() {
            return Err(invalid(
                "use at least one layer and a width divisible by four and the head count",
            ));
        }
        let c = i64::try_from(width).map_err(|_| invalid("use an Int64 feature width"))?;
        let h = i64::try_from(heads).map_err(|_| invalid("use an Int64 head count"))?;
        let q =
            i64::try_from(self.queries.get()).map_err(|_| invalid("use an Int64 query count"))?;
        let batch = op.shape_span(image, 0..1)?;
        let extent = |axis: usize| {
            op.type_info(image)
                .map(|ty| ty.and_then(|t| t.shape.get(axis)?.as_const()))
        };
        let (height, grid_width) = (extent(1)?, extent(2)?);
        let y_coords = grid_coords(op, image, 1, height)?;
        let x_coords = if height.is_some() && height == grid_width {
            y_coords.clone()
        } else {
            grid_coords(op, image, 2, grid_width)?
        };
        let vision_key = op.add(image, pos)?;
        let vision_key = op.reshape_to(&vision_key, &[0, -1, c])?;
        let vision = match rows {
            Some(rows) => rows.clone(),
            None => op.reshape_to(image, &[0, -1, c])?,
        };
        let prompt_bias = prompt_bias(op, mask)?;
        let expand = |op: &mut OpBuilder<'_>, p: &Parameter, dim: [i64; 2]| {
            let shape = op.concatenate_dims(&[(&batch).into(), Input::Ints(&dim)])?;
            let tensor = read_parameter(op, p, DataType::Float32)?;
            op.onnx("Expand", &[(&tensor).into(), (&shape).into()], &[])
        };
        let presence = expand(op, &self.presence, [1, c])?;
        let queries = expand(op, &self.query_embed, [q, c])?;
        let mut state = concat(op, &[(&presence).into(), (&queries).into()], 1)?;
        let references = expand(op, &self.references, [q, 4])?;
        let mut boxes = op.unary("Sigmoid", &references)?;
        let mut hidden = Vec::new();
        let mut previous = Vec::new();
        let mut presence = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let (next, output, refined, logit) = op.with_scope(format!("layers/{i}"), |op| {
                let x = coordinate(op, &boxes, 0)?;
                let y = coordinate(op, &boxes, 1)?;
                let w = coordinate(op, &boxes, 2)?;
                let h_box = coordinate(op, &boxes, 3)?;
                let sine = sine_coordinates(op, [&y, &x, &w, &h_box], width / 2)?;
                let sine_inputs = sine.iter().map(Input::from).collect::<Vec<_>>();
                let sine = concat(op, &sine_inputs, 2)?;
                let query_pos = self.query_position.forward(op, sine)?;
                let query_pos = pad(op, &query_pos, &[0, 1, 0, 0, 0, 0])?;
                let bx = spatial_bias(op, &x, &w, &x_coords, &self.box_bias[0])?;
                let by = spatial_bias(op, &y, &h_box, &y_coords, &self.box_bias[1])?;
                let bx = unsqueeze(op, &bx, &[2])?;
                let by = unsqueeze(op, &by, &[3])?;
                let bias = op.add(&by, &bx)?;
                let bias = op.reshape_to(&bias, &[0, 0, -1, h])?;
                let bias = op.transpose(&bias, &[0, 3, 1, 2])?;
                let bias = pad(op, &bias, &[0, 0, 1, 0, 0, 0, 0, 0])?;

                let qk = op.add(&state, &query_pos)?;
                let branch = layer
                    .self_attention
                    .forward(op, [&qk, &qk, &state], h, None)?;
                let skip = op.add(&state, &branch)?;
                let state = layer.norms[0].forward(op, skip)?;
                let query = op.add(&state, &query_pos)?;
                let branch = layer.prompt_attention.forward(
                    op,
                    [&query, prompt, prompt],
                    h,
                    Some(&prompt_bias),
                )?;
                let skip = op.add(&state, &branch)?;
                let state = layer.norms[1].forward(op, skip)?;
                let query = op.add(&state, &query_pos)?;
                let branch = layer.vision_attention.forward(
                    op,
                    [&query, &vision_key, &vision],
                    h,
                    Some(&bias),
                )?;
                let skip = op.add(&state, &branch)?;
                let state = layer.norms[2].forward(op, skip)?;
                let branch = layer.mlp.forward(op, state.clone())?;
                let skip = op.add(&state, &branch)?;
                let state = layer.norms[3].forward(op, skip)?;

                let queries = slice_rows(op, &state, 1, i64::MAX)?;
                let output = self.output_norm.forward(op, queries)?;
                let delta = head(op, &self.box_head, output.clone())?;
                let logits = inverse_sigmoid(op, &boxes)?;
                let refined = op.add(&delta, &logits)?;
                let refined = op.unary("Sigmoid", &refined)?;
                // Box refinement feeds every layer. Presence only feeds readout.
                if !history && i + 1 < self.layers.len() {
                    return Ok((state, output, refined, None));
                }
                let token = slice_rows(op, &state, 0, 1)?;
                let token = self.presence_norm.forward(op, token)?;
                let logit = head(op, &self.presence_head, token)?;
                let logit = op.onnx("Squeeze", &[(&logit).into(), Input::Ints(&[2])], &[])?;
                let logit = clip(op, &logit, -10., 10.)?;
                Ok((state, output, refined, Some(logit)))
            })?;
            state = next;
            if let Some(logit) = logit {
                if !history {
                    return Ok(QueryOutputs {
                        hidden: output,
                        references: None,
                        presence: logit,
                        boxes: refined,
                    });
                }
                hidden.push(unsqueeze(op, &output, &[0])?);
                previous.push(unsqueeze(op, &boxes, &[0])?);
                presence.push(unsqueeze(op, &logit, &[0])?);
            }
            boxes = refined;
        }
        let stacked = |op: &mut OpBuilder<'_>, rows: &[Value]| {
            if let [single] = rows {
                return Ok(single.clone());
            }
            concat(op, &rows.iter().map(Input::from).collect::<Vec<_>>(), 0)
        };
        Ok(QueryOutputs {
            hidden: stacked(op, &hidden)?,
            references: Some(stacked(op, &previous)?),
            presence: stacked(op, &presence)?,
            boxes,
        })
    }
}

fn concat(op: &mut OpBuilder<'_>, inputs: &[Input<'_>], axis: i64) -> Result<Value> {
    op.onnx("Concat", inputs, &[("axis", Attribute::Int(axis))])
}

fn coordinate(op: &mut OpBuilder<'_>, boxes: &Value, i: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[boxes.into(), Input::I64(i)],
        &[("axis", Attribute::Int(2))],
    )
}

fn grid_coords(
    op: &mut OpBuilder<'_>,
    image: &Value,
    axis: i64,
    extent: Option<i64>,
) -> Result<Value> {
    let length = match extent {
        Some(n) => op.literal_value(Input::I64(n))?,
        None => dimension(op, image, axis)?,
    };
    let coords = op.onnx(
        "Range",
        &[Input::I64(0), (&length).into(), Input::I64(1)],
        &[],
    )?;
    let coords = op.cast(&coords, DataType::Float32)?;
    let length = op.cast(&length, DataType::Float32)?;
    op.onnx("Div", &[(&coords).into(), (&length).into()], &[])
}

fn spatial_bias(
    op: &mut OpBuilder<'_>,
    center: &Value,
    extent: &Value,
    coords: &Value,
    mlp: &Mlp,
) -> Result<Value> {
    let half = op.onnx("Mul", &[extent.into(), Input::F32(0.5)], &[])?;
    let left = op.sub(center, &half)?;
    let right = op.add(center, &half)?;
    let left = unsqueeze(op, &left, &[2])?;
    let right = unsqueeze(op, &right, &[2])?;
    let left = op.sub(coords, &left)?;
    let right = op.sub(coords, &right)?;
    let left = unsqueeze(op, &left, &[3])?;
    let right = unsqueeze(op, &right, &[3])?;
    let delta = concat(op, &[(&left).into(), (&right).into()], 3)?;
    let delta = op.onnx("Mul", &[(&delta).into(), Input::F32(8.)], &[])?;
    let sign = op.unary("Sign", &delta)?;
    let delta = op.unary("Abs", &delta)?;
    let delta = op.onnx("Add", &[(&delta).into(), Input::F32(1.)], &[])?;
    let delta = op.unary("Log", &delta)?;
    let delta = op.mul(&sign, &delta)?;
    let delta = op.onnx("Div", &[(&delta).into(), Input::F32(8f32.ln())], &[])?;
    mlp.forward(op, delta)
}

fn pad(op: &mut OpBuilder<'_>, x: &Value, pads: &[i64]) -> Result<Value> {
    op.onnx("Pad", &[x.into(), Input::Ints(pads)], &[])
}

fn slice_rows(op: &mut OpBuilder<'_>, x: &Value, start: i64, end: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            x.into(),
            Input::Ints(&[start]),
            Input::Ints(&[end]),
            Input::Ints(&[1]),
        ],
        &[],
    )
}

fn head(op: &mut OpBuilder<'_>, [a, b, c]: &[Linear; 3], x: Value) -> Result<Value> {
    let x = a.forward(op, x)?;
    let x = Activation::Relu.forward(op, x)?;
    let x = b.forward(op, x)?;
    let x = Activation::Relu.forward(op, x)?;
    c.forward(op, x)
}

fn clip(op: &mut OpBuilder<'_>, x: &Value, min: f32, max: f32) -> Result<Value> {
    op.onnx("Clip", &[x.into(), Input::F32(min), Input::F32(max)], &[])
}

fn inverse_sigmoid(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let x = clip(op, x, 0., 1.)?;
    let complement = op.onnx("Sub", &[Input::F32(1.), (&x).into()], &[])?;
    let a = op.onnx("Max", &[(&x).into(), Input::F32(1e-3)], &[])?;
    let b = op.onnx("Max", &[(&complement).into(), Input::F32(1e-3)], &[])?;
    let ratio = op.onnx("Div", &[(&a).into(), (&b).into()], &[])?;
    op.unary("Log", &ratio)
}
