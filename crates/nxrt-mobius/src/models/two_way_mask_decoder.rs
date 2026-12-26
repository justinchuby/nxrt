//! Decode all mask candidates from sparse prompts and a spatial feature pyramid.

use super::{
    absolute_seq2seq::{dimension, unsqueeze},
    two_way_spatial_attention::{SpatialFeedForward, TwoWayGuidance, TwoWaySpatialAttention},
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{Activation, LayerNorm, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Dim, Graph};

const FLOAT: DataType = DataType::Float32;

pub enum MaskSelection {
    All,
    Multimask,
    Single,
    StableSingle { delta: f32, threshold: f32 },
}

pub struct TwoWayMaskDecoder {
    pub transformer: TwoWaySpatialAttention,
    pub output_tokens: [Parameter; 3],
    pub upscale: [[Parameter; 2]; 2],
    pub upscale_norm: LayerNorm,
    pub skips: [[Parameter; 2]; 2],
    pub hypernetworks: Vec<SpatialFeedForward>,
    pub iou: SpatialFeedForward,
    pub object_score: SpatialFeedForward,
}

impl TwoWayMaskDecoder {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        self.build_with_selection(MaskSelection::All, limits)
    }

    pub fn build_with_selection(&self, selection: MaskSelection, limits: Limits) -> Result<Graph> {
        self.build_with_guidance(selection, TwoWayGuidance::default(), limits)
    }

    pub fn build_with_guidance(
        &self,
        selection: MaskSelection,
        guidance: TwoWayGuidance,
        limits: Limits,
    ) -> Result<Graph> {
        let width = self.transformer.width.get();
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("two_way_mask_decoder");
        let batch = graph.symbol("batch")?;
        let sets = graph.symbol("prompt_sets")?;
        let rows = graph.symbol("prompt_tokens")?;
        let h = graph.symbol("height")?;
        let w = graph.symbol("width")?;
        let image = graph.input("image_embeddings", FLOAT, vec![batch, width.into(), h, w])?;
        let dense = graph.input(
            "dense_prompt_embeddings",
            FLOAT,
            vec![batch, width.into(), h, w],
        )?;
        let pos = graph.input("image_positions", FLOAT, vec![1.into(), width.into(), h, w])?;
        let sparse = graph.input(
            "sparse_prompt_embeddings",
            FLOAT,
            vec![batch, sets, rows, width.into()],
        )?;
        let [fine, middle] = self.skip_inputs(&mut graph, batch, None)?;
        self.finish_with_guidance(
            graph,
            selection,
            [image, dense, pos, sparse, fine, middle],
            guidance,
        )
    }

    pub(super) fn skip_inputs(
        &self,
        graph: &mut GraphBuilder,
        batch: Dim,
        fixed_side: Option<usize>,
    ) -> Result<[Value; 2]> {
        let width = self.transformer.width.get();
        let mut shape = |scale: usize| -> Result<[Dim; 2]> {
            if let Some(side) = fixed_side {
                let extent = side
                    .checked_mul(scale)
                    .filter(|&v| i64::try_from(v).is_ok())
                    .ok_or_else(|| {
                        MobiusError::InvalidArgument("tracker skip grid exceeds ONNX Int64".into())
                    })?;
                Ok([extent.into(); 2])
            } else {
                Ok([
                    graph.symbol(&format!("height_{scale}x"))?,
                    graph.symbol(&format!("width_{scale}x"))?,
                ])
            }
        };
        let [h2, w2] = shape(2)?;
        let [h4, w4] = shape(4)?;
        let fine = graph.input(
            "high_res_features.0",
            FLOAT,
            vec![batch, width.into(), h4, w4],
        )?;
        let middle = graph.input(
            "high_res_features.1",
            FLOAT,
            vec![batch, width.into(), h2, w2],
        )?;
        Ok([fine, middle])
    }

    pub(super) fn finish(
        &self,
        graph: GraphBuilder,
        selection: MaskSelection,
        inputs: [Value; 6],
    ) -> Result<Graph> {
        self.finish_with_guidance(graph, selection, inputs, TwoWayGuidance::default())
    }

    fn finish_with_guidance(
        &self,
        mut graph: GraphBuilder,
        selection: MaskSelection,
        inputs: [Value; 6],
        guidance: TwoWayGuidance,
    ) -> Result<Graph> {
        let [masks, iou, mask_tokens, obj] =
            self.forward(&mut graph, selection, inputs, guidance)?;
        graph.output("pred_masks", &masks)?;
        graph.output("iou_scores", &iou)?;
        graph.output("mask_tokens", &mask_tokens)?;
        graph.output("object_score_logits", &obj)?;
        graph.finish()
    }

    pub(super) fn forward(
        &self,
        graph: &mut GraphBuilder,
        selection: MaskSelection,
        [image, dense, pos, sparse, fine, middle]: [Value; 6],
        guidance: TwoWayGuidance,
    ) -> Result<[Value; 4]> {
        let c = i64::try_from(self.transformer.width.get())
            .ok()
            .filter(|c| c % 8 == 0)
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "two-way mask decoder needs an Int64 hidden width divisible by eight".into(),
                )
            })?;
        let count = i64::try_from(self.hypernetworks.len())
            .ok()
            .filter(|&count| count > 0 && count < i64::MAX - 2)
            .ok_or_else(|| {
                MobiusError::InvalidArgument(
                    "two-way mask decoder requires at least one mask hypernetwork".into(),
                )
            })?;
        let guidance = guidance.inputs(graph, None, self.transformer.width.get().into())?;
        let mut op = graph.ops();
        let sparse_shape = op.shape(&sparse)?;
        let leading = slice(&mut op, &sparse_shape, 0, 0, 2)?;
        let image = op.add(&image, &dense)?;
        let image_shape = op.shape(&image)?;
        let spatial = slice(&mut op, &image_shape, 0, 2, 4)?;

        let [obj, iou, masks] = &self.output_tokens;
        let obj = read_parameter(&mut op, obj, FLOAT)?;
        let iou = read_parameter(&mut op, iou, FLOAT)?;
        let masks = read_parameter(&mut op, masks, FLOAT)?;
        let output_tokens = concat(&mut op, &[(&obj).into(), (&iou).into(), (&masks).into()], 0)?;
        let token_shape = concat(
            &mut op,
            &[(&leading).into(), Input::Ints(&[count + 2, c])],
            0,
        )?;
        let output_tokens = op.onnx(
            "Expand",
            &[(&output_tokens).into(), (&token_shape).into()],
            &[],
        )?;
        let tokens = concat(&mut op, &[(&output_tokens).into(), (&sparse).into()], 2)?;
        let token_len = dimension(&mut op, &sparse, 2)?;
        let token_len = op.onnx("Add", &[(&token_len).into(), Input::I64(count + 2)], &[])?;
        let token_len = unsqueeze(&mut op, &token_len, &[0])?;
        let token_shape = concat(
            &mut op,
            &[Input::Ints(&[-1]), (&token_len).into(), Input::Ints(&[c])],
            0,
        )?;
        let tokens = op.onnx("Reshape", &[(&tokens).into(), (&token_shape).into()], &[])?;
        let image = repeat_map(&mut op, &image, &leading, c)?;
        let pos = repeat_map(&mut op, &pos, &leading, c)?;
        let rows = |op: &mut OpBuilder<'_>, x| {
            let x = op.reshape_to(x, &[0, c, -1])?;
            op.transpose(&x, &[0, 2, 1])
        };
        let image = rows(&mut op, &image)?;
        let pos = rows(&mut op, &pos)?;
        let [tokens, image] = op.with_scope("transformer", |op| {
            self.transformer
                .forward(op, &tokens, &image, &pos, &guidance)
        })?;
        let image = op.transpose(&image, &[0, 2, 1])?;
        let image_shape = concat(&mut op, &[Input::Ints(&[-1, c]), (&spatial).into()], 0)?;
        let image = op.onnx("Reshape", &[(&image).into(), (&image_shape).into()], &[])?;
        let middle = convolution(&mut op, &middle, &self.skips[1], false)?;
        let middle = repeat_map(&mut op, &middle, &leading, c / 4)?;
        let fine = convolution(&mut op, &fine, &self.skips[0], false)?;
        let fine = repeat_map(&mut op, &fine, &leading, c / 8)?;
        let up = convolution(&mut op, &image, &self.upscale[0], true)?;
        let up = op.add(&up, &middle)?;
        let up = op.transpose(&up, &[0, 2, 3, 1])?;
        let up = self.upscale_norm.forward(&mut op, up)?;
        let up = Activation::GeluErf.forward(&mut op, up)?;
        let up = op.transpose(&up, &[0, 3, 1, 2])?;
        let up = convolution(&mut op, &up, &self.upscale[1], true)?;
        let up = op.add(&up, &fine)?;
        let up = Activation::GeluErf.forward(&mut op, up)?;

        let mask_tokens = slice(&mut op, &tokens, 1, 2, count + 2)?;
        let hyper = self
            .hypernetworks
            .iter()
            .enumerate()
            .map(|(i, head)| {
                let row = gather(&mut op, &mask_tokens, i as i64)?;
                let row = head.forward(&mut op, row)?;
                unsqueeze(&mut op, &row, &[1])
            })
            .collect::<Result<Vec<_>>>()?;
        let hyper = concat(
            &mut op,
            &hyper.iter().map(Input::from).collect::<Vec<_>>(),
            1,
        )?;
        let up_shape = op.shape(&up)?;
        let up_spatial = slice(&mut op, &up_shape, 0, 2, 4)?;
        let up = op.reshape_to(&up, &[0, c / 8, -1])?;
        let masks = op.matmul(&hyper, &up)?;
        let mask_shape = concat(
            &mut op,
            &[
                (&leading).into(),
                Input::Ints(&[count]),
                (&up_spatial).into(),
            ],
            0,
        )?;
        let masks = op.onnx("Reshape", &[(&masks).into(), (&mask_shape).into()], &[])?;
        let iou = gather(&mut op, &tokens, 1)?;
        let iou = self.iou.forward(&mut op, iou)?;
        let iou = op.unary("Sigmoid", &iou)?;
        let obj = gather(&mut op, &tokens, 0)?;
        let obj = self.object_score.forward(&mut op, obj)?;
        let iou = restore(&mut op, &leading, &iou, &[count])?;
        let obj = restore(&mut op, &leading, &obj, &[1])?;
        let mask_tokens = restore(&mut op, &leading, &mask_tokens, &[count, c])?;
        let [masks, iou, mask_tokens] =
            select(&mut op, selection, [masks, iou, mask_tokens], count)?;
        Ok([masks, iou, mask_tokens, obj])
    }
}

fn select(
    op: &mut OpBuilder<'_>,
    selection: MaskSelection,
    [masks, iou, tokens]: [Value; 3],
    count: i64,
) -> Result<[Value; 3]> {
    if matches!(selection, MaskSelection::All) {
        return Ok([masks, iou, tokens]);
    }
    if matches!(
        selection,
        MaskSelection::Multimask | MaskSelection::StableSingle { .. }
    ) && count < 2
    {
        return Err(MobiusError::InvalidArgument(
            "mask selection needs a primary candidate and at least one multimask alternative"
                .into(),
        ));
    }
    if matches!(selection, MaskSelection::Multimask) {
        return Ok([
            slice(op, &masks, 2, 1, count)?,
            slice(op, &iou, 2, 1, count)?,
            slice(op, &tokens, 2, 1, count)?,
        ]);
    }
    let primary = slice(op, &masks, 2, 0, 1)?;
    let primary_iou = slice(op, &iou, 2, 0, 1)?;
    // The upstream single-mask path retains token zero even on fallback.
    let token = slice(op, &tokens, 2, 0, 1)?;
    let MaskSelection::StableSingle { delta, threshold } = selection else {
        return Ok([primary, primary_iou, token]);
    };
    if !delta.is_finite() || delta < 0. || !(0. ..=1.).contains(&threshold) {
        return Err(MobiusError::InvalidArgument(
            "mask stability requires a finite nonnegative delta and a threshold in [0, 1]".into(),
        ));
    }
    let area = |op: &mut OpBuilder<'_>, boundary| {
        let keep = op.onnx("Greater", &[(&primary).into(), Input::F32(boundary)], &[])?;
        let keep = op.cast(&keep, DataType::Int64)?;
        op.onnx(
            "ReduceSum",
            &[(&keep).into(), Input::Ints(&[3, 4])],
            &[("keepdims", Attribute::Int(0))],
        )
    };
    let inner = area(op, delta)?;
    let outer = area(op, -delta)?;
    let empty = op.onnx("Equal", &[(&outer).into(), Input::I64(0)], &[])?;
    let outer = op.onnx("Max", &[(&outer).into(), Input::I64(1)], &[])?;
    let inner = op.cast(&inner, FLOAT)?;
    let outer = op.cast(&outer, FLOAT)?;
    let ratio = op.onnx("Div", &[(&inner).into(), (&outer).into()], &[])?;
    let stable = op.onnx(
        "GreaterOrEqual",
        &[(&ratio).into(), Input::F32(threshold)],
        &[],
    )?;
    let stable = op.onnx("Or", &[(&stable).into(), (&empty).into()], &[])?;
    let others = slice(op, &iou, 2, 1, count)?;
    let best = op.onnx(
        "ArgMax",
        &[(&others).into()],
        &[
            ("axis", Attribute::Int(2)),
            ("keepdims", Attribute::Int(1)),
            ("select_last_index", Attribute::Int(0)),
        ],
    )?;
    let best = op.onnx("Add", &[(&best).into(), Input::I64(1)], &[])?;
    let best = unsqueeze(op, &best, &[3])?;
    let gather = |op: &mut OpBuilder<'_>, x: &Value| {
        op.onnx(
            "GatherND",
            &[x.into(), (&best).into()],
            &[("batch_dims", Attribute::Int(2))],
        )
    };
    let best_masks = gather(op, &masks)?;
    let best_iou = gather(op, &iou)?;
    let keep_primary = unsqueeze(op, &stable, &[3, 4])?;
    let masks = op.onnx(
        "Where",
        &[
            (&keep_primary).into(),
            (&primary).into(),
            (&best_masks).into(),
        ],
        &[],
    )?;
    let iou = op.onnx(
        "Where",
        &[(&stable).into(), (&primary_iou).into(), (&best_iou).into()],
        &[],
    )?;
    Ok([masks, iou, token])
}

fn repeat_map(op: &mut OpBuilder<'_>, x: &Value, leading: &Value, c: i64) -> Result<Value> {
    let shape = op.shape(x)?;
    let spatial = slice(op, &shape, 0, 2, 4)?;
    let expanded = concat(
        op,
        &[leading.into(), Input::Ints(&[c]), (&spatial).into()],
        0,
    )?;
    let x = unsqueeze(op, x, &[1])?;
    let x = op.onnx("Expand", &[(&x).into(), (&expanded).into()], &[])?;
    let folded = concat(op, &[Input::Ints(&[-1, c]), (&spatial).into()], 0)?;
    op.onnx("Reshape", &[(&x).into(), (&folded).into()], &[])
}

fn restore(op: &mut OpBuilder<'_>, leading: &Value, x: &Value, tail: &[i64]) -> Result<Value> {
    let shape = concat(op, &[leading.into(), Input::Ints(tail)], 0)?;
    op.onnx("Reshape", &[x.into(), (&shape).into()], &[])
}

fn convolution(
    op: &mut OpBuilder<'_>,
    x: &Value,
    [weight, bias]: &[Parameter; 2],
    up: bool,
) -> Result<Value> {
    let w = read_parameter(op, weight, FLOAT)?;
    let b = read_parameter(op, bias, FLOAT)?;
    let args = [x.into(), (&w).into(), (&b).into()];
    if up {
        op.onnx(
            "ConvTranspose",
            &args,
            &[("strides", Attribute::Ints(vec![2; 2]))],
        )
    } else {
        op.onnx("Conv", &args, &[])
    }
}

fn gather(op: &mut OpBuilder<'_>, x: &Value, i: i64) -> Result<Value> {
    op.onnx(
        "Gather",
        &[x.into(), Input::I64(i)],
        &[("axis", Attribute::Int(1))],
    )
}

fn slice(op: &mut OpBuilder<'_>, x: &Value, axis: i64, start: i64, end: i64) -> Result<Value> {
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

fn concat(op: &mut OpBuilder<'_>, args: &[Input<'_>], axis: i64) -> Result<Value> {
    op.onnx("Concat", args, &[("axis", Attribute::Int(axis))])
}
