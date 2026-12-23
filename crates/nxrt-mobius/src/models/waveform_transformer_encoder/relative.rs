use super::{DTYPE, WaveformTransformerEncoder, invalid};
use crate::{
    Result,
    builder::{Input, Module, OpBuilder, Value},
    component::LinearWeights,
    nn::read_parameter,
};
use nxrt_ir::{Attribute, DataType};

pub struct RelativeGate {
    pub projection: LinearWeights,
    pub scale: String,
}

pub struct GatedRelativePosition {
    pub table: String,
    pub buckets: usize,
    pub max_distance: usize,
    pub gates: Vec<RelativeGate>,
}

pub(super) struct RelativeAttention<'a> {
    pub bias: &'a Value,
    pub gate: &'a RelativeGate,
}

impl WaveformTransformerEncoder {
    pub(super) fn relative_bias(
        &self,
        op: &mut OpBuilder<'_>,
        frames: &Value,
        relative: &GatedRelativePosition,
    ) -> Result<Value> {
        let half = relative.buckets / 2;
        let exact = half / 2;
        if exact == 0
            || !relative.buckets.is_multiple_of(2)
            || i64::try_from(relative.buckets).is_err()
            || relative.max_distance <= exact
            || relative.gates.len() != self.layers.len()
        {
            return Err(invalid(format!(
                "gated relative attention needs even buckets >= 4, max distance above the exact span and one gate per layer; got buckets={}, exact={exact}, distance={}, gates={}, layers={}",
                relative.buckets,
                relative.max_distance,
                relative.gates.len(),
                self.layers.len(),
            )));
        }
        let table = self.parameter(&relative.table, Some(&[relative.buckets, self.heads]))?;
        let tokens = Self::bounded_tokens(op, frames, self.heads)?;
        let index = op.onnx(
            "Range",
            &[Input::I64(0), (&tokens).into(), Input::I64(1)],
            &[],
        )?;
        let row = op.onnx("Unsqueeze", &[(&index).into(), Input::Ints(&[1])], &[])?;
        let col = op.onnx("Unsqueeze", &[(&index).into(), Input::Ints(&[0])], &[])?;
        let delta = op.sub(&col, &row)?;
        let positive = op.onnx("Greater", &[(&delta).into(), Input::I64(0)], &[])?;
        let side = op.onnx(
            "Where",
            &[(&positive).into(), Input::I64(half as i64), Input::I64(0)],
            &[],
        )?;
        let distance = op.unary("Abs", &delta)?;
        let exact_bucket = op.onnx("Less", &[(&distance).into(), Input::I64(exact as i64)], &[])?;
        let nonzero = op.onnx("Max", &[(&distance).into(), Input::I64(1)], &[])?;
        let float = op.cast(&nonzero, DTYPE)?;
        let ratio = op.onnx("Div", &[(&float).into(), Input::F32(exact as f32)], &[])?;
        let log = op.unary("Log", &ratio)?;
        let denominator = (relative.max_distance as f64 / exact as f64).ln() as f32;
        let fraction = op.onnx("Div", &[(&log).into(), Input::F32(denominator)], &[])?;
        let large = op.onnx(
            "Mul",
            &[(&fraction).into(), Input::F32((half - exact) as f32)],
            &[],
        )?;
        let large = op.onnx("Add", &[(&large).into(), Input::F32(exact as f32)], &[])?;
        let large = op.cast(&large, DataType::Int64)?;
        let large = op.onnx(
            "Min",
            &[(&large).into(), Input::I64((half - 1) as i64)],
            &[],
        )?;
        let bucket = op.onnx(
            "Where",
            &[(&exact_bucket).into(), (&distance).into(), (&large).into()],
            &[],
        )?;
        let bucket = op.add(&side, &bucket)?;
        let table = read_parameter(op, &table, DTYPE)?;
        let bias = op.onnx("Gather", &[(&table).into(), (&bucket).into()], &[])?;
        op.transpose(&bias, &[2, 0, 1])
    }

    pub(super) fn bounded_tokens(
        op: &mut OpBuilder<'_>,
        frames: &Value,
        heads: usize,
    ) -> Result<Value> {
        let shape = op.shape(frames)?;
        let batch = op.onnx("Gather", &[(&shape).into(), Input::I64(0)], &[])?;
        let tokens = op.onnx("Gather", &[(&shape).into(), Input::I64(1)], &[])?;
        // Bound each quadratic score temporary, dividing first to avoid overflow.
        op.with_scope("check_relative_score_element_limit", |op| {
            const MAX_SCORES: usize = 64 * 1024 * 1024;
            let batch = op.onnx("Max", &[(&batch).into(), Input::I64(1)], &[])?;
            let nonempty = op.onnx("Max", &[(&tokens).into(), Input::I64(1)], &[])?;
            let row = op.onnx(
                "Div",
                &[Input::I64((MAX_SCORES / heads) as i64), (&batch).into()],
                &[],
            )?;
            let row = op.div(&row, &nonempty)?;
            let allowed = op.onnx("LessOrEqual", &[(&tokens).into(), (&row).into()], &[])?;
            let index = op.onnx(
                "Where",
                &[(&allowed).into(), Input::I64(0), Input::I64(1)],
                &[],
            )?;
            let tokens = op.onnx("Unsqueeze", &[(&tokens).into(), Input::Ints(&[0])], &[])?;
            op.onnx("Gather", &[(&tokens).into(), (&index).into()], &[])
        })
    }

    pub(super) fn gated_attention(
        &self,
        op: &mut OpBuilder<'_>,
        input: &Value,
        [q, k, v]: [&Value; 3],
        keys: Option<&Value>,
        relative: RelativeAttention<'_>,
        width: usize,
    ) -> Result<Value> {
        let heads = self.heads;
        let head_width = width / heads;
        let split = |op: &mut OpBuilder<'_>, value: &Value| {
            let value = op.reshape_to(value, &[0, 0, heads as i64, head_width as i64])?;
            op.transpose(&value, &[0, 2, 1, 3])
        };
        let gate_input = split(op, input)?;
        let linear = self.linear(&relative.gate.projection)?;
        if linear.input_width() != head_width || linear.output_width() != 8 {
            return Err(invalid(
                "relative gate must project each head to two groups of four",
            ));
        }
        let gate = linear.forward(op, gate_input)?;
        let gate = op.reshape_to(&gate, &[0, 0, 0, 2, 4])?;
        let gate = op.onnx(
            "ReduceSum",
            &[(&gate).into(), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let gate = op.unary("Sigmoid", &gate)?;
        let [a, b]: [Value; 2] = op
            .onnx_multi(
                "Split",
                2,
                &[(&gate).into(), Input::Ints(&[1, 1])],
                &[("axis", Attribute::Int(-1))],
            )?
            .try_into()
            .map_err(|_| invalid("relative gate split did not produce both branches"))?;
        let scale = self.parameter(&relative.gate.scale, Some(&[1, heads, 1, 1]))?;
        let scale = read_parameter(op, &scale, DTYPE)?;
        let b = op.mul(&b, &scale)?;
        let b = op.onnx("Sub", &[(&b).into(), Input::F32(1.)], &[])?;
        let factor = op.mul(&a, &b)?;
        let factor = op.onnx("Add", &[(&factor).into(), Input::F32(2.)], &[])?;
        let bias = op.mul(&factor, relative.bias)?;
        let q = split(op, q)?;
        let scale = (head_width as f64).sqrt().recip() as f32;
        let q = op.onnx("Mul", &[(&q).into(), Input::F32(scale)], &[])?;
        let k = split(op, k)?;
        let k = op.transpose(&k, &[0, 1, 3, 2])?;
        let v = split(op, v)?;
        let scores = op.matmul(&q, &k)?;
        let mut scores = op.add(&scores, &bias)?;
        if let Some(keys) = keys {
            scores = op.onnx(
                "Where",
                &[keys.into(), (&scores).into(), Input::F32(f32::NEG_INFINITY)],
                &[],
            )?;
        }
        let probabilities = op.onnx(
            "Softmax",
            &[(&scores).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let result = op.matmul(&probabilities, &v)?;
        let result = op.transpose(&result, &[0, 2, 1, 3])?;
        op.reshape_to(&result, &[0, 0, width as i64])
    }
}
