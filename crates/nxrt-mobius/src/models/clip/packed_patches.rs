//! Padded patch sequences with per-image antialiased positional resampling.
use super::{bad, probe::ProbePool};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Value},
    component::LinearWeights,
    models::absolute_seq2seq::{
        AbsoluteSequence, Seq2SeqLayer, StackNormalization, additive_mask, dimension,
        key_visibility, unsqueeze,
    },
    models::encoder::mean_pool,
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType, Graph};

pub struct PackedPatchTower {
    pub encoder: AbsoluteSequence,
    pub layers: Vec<Seq2SeqLayer>,
    pub norm: StackNormalization,
    pub heads: usize,
    pub patches: LinearWeights,
    pub positions: String,
    pub pooler: Option<ProbePool>,
}

impl PackedPatchTower {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("packed_patch_vision");
        let (hidden, pooled) = self.encode_images(&mut graph)?;
        graph.output("last_hidden_state", &hidden)?;
        if let Some(pooled) = pooled {
            graph.output("pooler_output", &pooled)?;
        }
        graph.finish()
    }

    pub(super) fn pooler_width(&self) -> Option<usize> {
        self.pooler.as_ref().map(ProbePool::width)
    }

    /// Classify the masked mean of the final patch rows. A missing affine
    /// represents the source model's identity classifier.
    pub fn build_classifier(
        &self,
        classifier: Option<&LinearWeights>,
        limits: Limits,
    ) -> Result<Graph> {
        let classifier = classifier
            .map(|weights| self.encoder.linear(weights))
            .transpose()?;
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("packed_patch_classification");
        let (hidden, mask, _) = self.encode_patches(&mut graph)?;
        let mut op = graph.ops();
        let pooled = mean_pool(&mut op, hidden, Some(&mask))?;
        let logits = if let Some(classifier) = classifier {
            classifier.forward(&mut op, pooled)?
        } else {
            pooled
        };
        graph.output("logits", &logits)?;
        graph.finish()
    }

    pub(super) fn encode_images(&self, graph: &mut GraphBuilder) -> Result<(Value, Option<Value>)> {
        let (hidden, _, visibility) = self.encode_patches(graph)?;
        let pooled = self
            .pooler
            .as_ref()
            .map(|p| p.encode(&mut graph.ops(), &hidden, Some(&visibility)))
            .transpose()?;
        Ok((hidden, pooled))
    }

    fn encode_patches(&self, graph: &mut GraphBuilder) -> Result<(Value, Value, Value)> {
        let patch = self.encoder.linear(&self.patches)?;
        let positions = self.encoder.parameter(&self.positions)?;
        let [rows, hidden] = positions.binding().logical_shape.as_slice() else {
            return Err(bad(
                "packed patch positions",
                "supply the original rank-two position table",
            ));
        };
        let side = rows.isqrt();
        if side == 0
            || side * side != *rows
            || *hidden != patch.output_width()
            || *hidden != self.encoder.hidden
            || i64::try_from(*rows).is_err()
        {
            return Err(bad(
                "packed patch positions",
                &format!(
                    "expected a nonempty square position grid matching the encoder width {}; got [{rows}, {hidden}]",
                    self.encoder.hidden
                ),
            ));
        }
        let batch = graph.symbol("images")?;
        let length = graph.symbol("patches")?;
        let pixels = graph.input(
            "pixel_values",
            DataType::Float32,
            vec![batch, length, patch.input_width().into()],
        )?;
        let mask = graph.input("pixel_attention_mask", DataType::Int64, vec![batch, length])?;
        let shapes = graph.input("spatial_shapes", DataType::Int64, vec![batch, 2.into()])?;
        let mut op = graph.ops();
        let length = dimension(&mut op, &pixels, 1)?;
        let table = read_parameter(&mut op, &positions, DataType::Float32)?;
        let position = resize_positions(&mut op, &table, &shapes, &length, side as i64)?;
        let patches = patch.forward(&mut op, pixels)?;
        let features = op.add(&patches, &position)?;
        let visibility = key_visibility(&mut op, &mask)?;
        let bias = additive_mask(&mut op, &visibility)?;
        let hidden = self.encoder.encode_features(
            &mut op,
            features,
            &self.layers,
            &self.norm,
            self.heads,
            &bias,
        )?;
        Ok((hidden, mask, visibility))
    }
}

fn resize_positions(
    op: &mut OpBuilder<'_>,
    table: &Value,
    shapes: &Value,
    length: &Value,
    side: i64,
) -> Result<Value> {
    let dest = op.onnx("Range", &[Input::I64(0), length.into(), Input::I64(1)], &[])?;
    let dest = unsqueeze(op, &dest, &[0, 2])?;
    let sizes = unsqueeze(op, shapes, &[1])?;
    let width = op.onnx(
        "Gather",
        &[(&sizes).into(), Input::Ints(&[1])],
        &[("axis", Attribute::Int(-1))],
    )?;
    let row = op.div(&dest, &width)?;
    let row_start = op.mul(&row, &width)?;
    let col = op.sub(&dest, &row_start)?;
    let coords = op.onnx(
        "Concat",
        &[(&row).into(), (&col).into()],
        &[("axis", Attribute::Int(-1))],
    )?;
    let count = op.onnx("ReduceProd", &[(&sizes).into(), Input::Ints(&[-1])], &[])?;
    let valid = op.onnx("Less", &[(&dest).into(), (&count).into()], &[])?;
    // Padded rows inherit the first resized position, independent of the key mask.
    let coords = op.onnx(
        "Where",
        &[(&valid).into(), (&coords).into(), Input::I64(0)],
        &[],
    )?;
    let coords = op.cast(&coords, DataType::Float32)?;
    let sizes = op.cast(&sizes, DataType::Float32)?;
    let scale = op.onnx("Div", &[Input::F32(side as f32), (&sizes).into()], &[])?;
    let support = op.onnx("Max", &[(&scale).into(), Input::F32(1.)], &[])?;
    let shifted = op.onnx("Add", &[(&coords).into(), Input::F32(0.5)], &[])?;
    let center = op.mul(&shifted, &scale)?;
    let center = op.onnx("Sub", &[(&center).into(), Input::F32(0.5)], &[])?;
    let center = unsqueeze(op, &center, &[-1])?;
    let support = unsqueeze(op, &support, &[-1])?;
    let src = op.onnx(
        "Range",
        &[Input::I64(0), Input::I64(side), Input::I64(1)],
        &[],
    )?;
    let src = op.cast(&src, DataType::Float32)?;
    let distance = op.sub(&src, &center)?;
    let distance = op.unary("Abs", &distance)?;
    let distance = op.div(&distance, &support)?;
    let weights = op.onnx("Sub", &[Input::F32(1.), (&distance).into()], &[])?;
    let weights = op.onnx("Max", &[(&weights).into(), Input::F32(0.)], &[])?;
    let norm = op.onnx("ReduceSum", &[(&weights).into(), Input::Ints(&[-1])], &[])?;
    let weights = op.div(&weights, &norm)?;
    let axis = |op: &mut OpBuilder<'_>, i| {
        op.onnx(
            "Gather",
            &[(&weights).into(), Input::I64(i)],
            &[("axis", Attribute::Int(2))],
        )
    };
    let ys = axis(op, 0)?;
    let xs = axis(op, 1)?;
    let ys = unsqueeze(op, &ys, &[-1])?;
    let xs = unsqueeze(op, &xs, &[-2])?;
    let weights = op.mul(&ys, &xs)?;
    let weights = op.reshape_to(&weights, &[0, 0, side * side])?;
    op.matmul(&weights, table)
}
