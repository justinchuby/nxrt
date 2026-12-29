//! Decode all mask candidates from sparse prompts and a spatial feature pyramid.

use super::{
    absolute_seq2seq::unsqueeze,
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

struct Candidates {
    c: i64,
    count: i64,
    leading: Value,
    image_rows: Value,
    feature: Value,
    mask_tokens: Value,
    iou: Value,
    obj: Value,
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
        let Candidates {
            c,
            count,
            leading,
            image_rows: image,
            feature,
            mask_tokens,
            iou,
            obj,
        } = self.candidates(graph, [&image, &dense, &pos, &sparse], guidance)?;
        let mut op = graph.ops();
        let spatial = op.shape_span(&feature, 2..4)?;
        let image = op.transpose(&image, &[0, 2, 1])?;
        let image_shape = op.concatenate_dims(&[Input::Ints(&[-1, c]), (&spatial).into()])?;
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
        let up_spatial = op.shape_span(&up, 2..4)?;
        let up = op.reshape_to(&up, &[0, c / 8, -1])?;
        let masks = op.matmul(&hyper, &up)?;
        let mask_shape = op.concatenate_dims(&[
            (&leading).into(),
            Input::Ints(&[count]),
            (&up_spatial).into(),
        ])?;
        let masks = op.onnx("Reshape", &[(&masks).into(), (&mask_shape).into()], &[])?;
        let mask_tokens = restore(&mut op, &leading, &mask_tokens, &[count, c])?;
        let [masks, iou, mask_tokens] =
            select(&mut op, selection, [masks, iou, mask_tokens], count)?;
        Ok([masks, iou, mask_tokens, obj])
    }

    // External masks already supply pixels. Only the alternative tokens and
    // their scores participate in pointer selection.
    pub(super) fn pointer_candidates(
        &self,
        graph: &mut GraphBuilder,
        inputs: [&Value; 4],
    ) -> Result<[Value; 3]> {
        let Candidates {
            c,
            count,
            leading,
            mask_tokens,
            iou,
            obj,
            ..
        } = self.candidates(graph, inputs, TwoWayGuidance::default())?;
        require_alternatives(count)?;
        let mut op = graph.ops();
        let tokens = restore(&mut op, &leading, &mask_tokens, &[count, c])?;
        Ok([
            slice(&mut op, &iou, 2, 1, count)?,
            slice(&mut op, &tokens, 2, 1, count)?,
            obj,
        ])
    }

    fn candidates(
        &self,
        graph: &mut GraphBuilder,
        [image, dense, pos, sparse]: [&Value; 4],
        guidance: TwoWayGuidance,
    ) -> Result<Candidates> {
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
        let leading = op.shape_span(sparse, 0..2)?;
        let feature = op.add(image, dense)?;

        let [obj, iou, masks] = &self.output_tokens;
        let obj = read_parameter(&mut op, obj, FLOAT)?;
        let iou = read_parameter(&mut op, iou, FLOAT)?;
        let masks = read_parameter(&mut op, masks, FLOAT)?;
        let output_tokens = concat(&mut op, &[(&obj).into(), (&iou).into(), (&masks).into()], 0)?;
        let token_shape =
            op.concatenate_dims(&[(&leading).into(), Input::Ints(&[count + 2, c])])?;
        let output_tokens = op.onnx(
            "Expand",
            &[(&output_tokens).into(), (&token_shape).into()],
            &[],
        )?;
        let tokens = concat(&mut op, &[(&output_tokens).into(), sparse.into()], 2)?;
        let token_len = op.shape_span(&tokens, 2..3)?;
        let token_shape =
            op.concatenate_dims(&[Input::Ints(&[-1]), (&token_len).into(), Input::Ints(&[c])])?;
        let tokens = op.onnx("Reshape", &[(&tokens).into(), (&token_shape).into()], &[])?;
        let single = op
            .type_info(sparse)?
            .and_then(|ty| ty.shape.get(1)?.as_const())
            == Some(1);
        let rows = |op: &mut OpBuilder<'_>, x: &Value| {
            // One prompt per image leaves the batch axis unchanged.
            let x = if single {
                expand_map(op, x, &leading, c)?.0
            } else {
                repeat_map(op, x, &leading, c)?
            };
            let x = op.reshape_to(&x, &[0, c, -1])?;
            op.transpose(&x, &[0, 2, 1])
        };
        let image = rows(&mut op, &feature)?;
        let pos = rows(&mut op, pos)?;
        let [tokens, image] = op.with_scope("transformer", |op| {
            self.transformer
                .forward(op, &tokens, &image, &pos, &guidance)
        })?;
        let mask_tokens = slice(&mut op, &tokens, 1, 2, count + 2)?;
        let iou = gather(&mut op, &tokens, 1)?;
        let iou = self.iou.forward(&mut op, iou)?;
        let iou = op.unary("Sigmoid", &iou)?;
        let obj = gather(&mut op, &tokens, 0)?;
        let obj = self.object_score.forward(&mut op, obj)?;
        let iou = restore(&mut op, &leading, &iou, &[count])?;
        let obj = restore(&mut op, &leading, &obj, &[1])?;
        Ok(Candidates {
            c,
            count,
            leading,
            image_rows: image,
            feature,
            mask_tokens,
            iou,
            obj,
        })
    }
}

fn require_alternatives(count: i64) -> Result<()> {
    if count < 2 {
        return Err(MobiusError::InvalidArgument(
            "mask selection needs a primary candidate and at least one multimask alternative"
                .into(),
        ));
    }
    Ok(())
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
    ) {
        require_alternatives(count)?;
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

fn expand_map(
    op: &mut OpBuilder<'_>,
    x: &Value,
    leading: &Value,
    c: i64,
) -> Result<(Value, Value)> {
    let spatial = op.shape_span(x, 2..4)?;
    let expanded = op.concatenate_dims(&[leading.into(), Input::Ints(&[c]), (&spatial).into()])?;
    let x = unsqueeze(op, x, &[1])?;
    let x = op.onnx("Expand", &[(&x).into(), (&expanded).into()], &[])?;
    Ok((x, spatial))
}
fn repeat_map(op: &mut OpBuilder<'_>, x: &Value, leading: &Value, c: i64) -> Result<Value> {
    let (x, spatial) = expand_map(op, x, leading, c)?;
    let folded = op.concatenate_dims(&[Input::Ints(&[-1, c]), (&spatial).into()])?;
    op.onnx("Reshape", &[(&x).into(), (&folded).into()], &[])
}

fn restore(op: &mut OpBuilder<'_>, leading: &Value, x: &Value, tail: &[i64]) -> Result<Value> {
    let shape = op.concatenate_dims(&[leading.into(), Input::Ints(tail)])?;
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
