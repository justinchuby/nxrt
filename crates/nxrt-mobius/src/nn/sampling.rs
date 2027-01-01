//! Portable categorical selection over the final axis of FP32 logits.
//! The caller supplies one uniform draw per row. Speculative executions
//! can thus discard a suffix without advancing a hidden random stream.
use super::*;

#[derive(Clone, Copy, Debug)]
pub struct Categorical {
    pub temperature: f32,
    pub temperature_last: bool,
    /// Zero retains the entire vocabulary.
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
}

fn argmax(op: &mut OpBuilder<'_>, scores: &Value, last: bool) -> Result<Value> {
    op.onnx(
        "ArgMax",
        &[scores.into()],
        &[
            ("axis", Attribute::Int(-1)),
            ("keepdims", Attribute::Int(1)),
            ("select_last_index", Attribute::Int(i64::from(last))),
        ],
    )
}

/// Return the lowest index among equally likely tokens, retaining the axis.
pub fn greedy(op: &mut OpBuilder<'_>, logits: &Value) -> Result<Value> {
    argmax(op, logits, false)
}

fn prefix(op: &mut OpBuilder<'_>, p: &Value) -> Result<Value> {
    op.onnx(
        "CumSum",
        &[p.into(), Input::I64(-1)],
        &[("exclusive", Attribute::Int(1))],
    )
}

fn mask(op: &mut OpBuilder<'_>, x: &Value, keep: &Value) -> Result<Value> {
    op.onnx(
        "Where",
        &[keep.into(), x.into(), Input::F32(f32::NEG_INFINITY)],
        &[],
    )
}

impl Categorical {
    /// Inputs have shapes [..., vocabulary] and [..., 1]. Every row must
    /// contain a finite score and no NaN or positive infinity. Draws are
    /// in [0, 1). The result has shape [..., 1] and dtype INT64.
    pub fn add_to(&self, op: &mut OpBuilder<'_>, logits: &Value, draw: &Value) -> Result<Value> {
        if !(self.temperature.is_finite()
            && self.temperature > 0.
            && self.top_p > 0.
            && self.top_p <= 1.
            && (0.0..=1.0).contains(&self.min_p))
        {
            return Err(invalid(
                "categorical selection requires finite positive temperature, top_p in (0,1] and min_p in [0,1]",
            ));
        }
        let scale = |op: &mut OpBuilder<'_>, x: &Value| {
            op.onnx("Div", &[x.into(), Input::F32(self.temperature)], &[])
        };
        let mut scores = logits.clone();
        if !self.temperature_last && self.temperature != 1. {
            scores = scale(op, &scores)?;
        }
        if self.top_k != 0 || self.top_p < 1. {
            let vocab = op
                .type_info(logits)?
                .and_then(|t| t.shape.last().and_then(|d| d.as_const()))
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    invalid("ranked sampling requires a positive known final vocabulary dimension")
                })?;
            let k = if self.top_k == 0 {
                vocab
            } else {
                i64::try_from(self.top_k).unwrap_or(vocab).min(vocab)
            };
            let [mut ranked, ids] = routed::topk_descending(op, &scores, k)?;
            if self.top_p < 1. {
                let p = op.unary("Softmax", &ranked)?;
                let before = prefix(op, &p)?;
                let keep = op.onnx("Less", &[(&before).into(), Input::F32(self.top_p)], &[])?;
                ranked = mask(op, &ranked, &keep)?;
            }
            // Return to token order before drawing, including ties.
            let shape = op.unary("Shape", &scores)?;
            let blank = op.onnx(
                "Expand",
                &[Input::F32(f32::NEG_INFINITY), (&shape).into()],
                &[],
            )?;
            scores = op.onnx(
                "ScatterElements",
                &[(&blank).into(), (&ids).into(), (&ranked).into()],
                &[("axis", Attribute::Int(-1))],
            )?;
        }
        if self.min_p > 0. {
            let p = op.unary("Softmax", &scores)?;
            let peak = op.onnx(
                "ReduceMax",
                &[(&p).into(), Input::Ints(&[-1])],
                &[("keepdims", Attribute::Int(1))],
            )?;
            let cutoff = op.onnx("Mul", &[(&peak).into(), Input::F32(self.min_p)], &[])?;
            let keep = op.onnx("GreaterOrEqual", &[(&p).into(), (&cutoff).into()], &[])?;
            scores = mask(op, &scores, &keep)?;
        }
        if self.temperature_last && self.temperature != 1. {
            scores = scale(op, &scores)?;
        }
        let p = op.unary("Softmax", &scores)?;
        // Pick the last nonempty interval whose left edge is <= the draw.
        // This also assigns a rounding residue to the final valid token.
        let left = prefix(op, &p)?;
        let started = op.onnx("LessOrEqual", &[(&left).into(), draw.into()], &[])?;
        let positive = op.onnx("Greater", &[(&p).into(), Input::F32(0.)], &[])?;
        let valid = op.onnx("And", &[(&started).into(), (&positive).into()], &[])?;
        let flags = op.cast(&valid, DataType::Float32)?;
        argmax(op, &flags, true)
    }
}

/// Count selected tokens to publish from each row, including the first
/// mismatch or stop token. Compare target samples with proposals in token
/// space. Both inputs have shape [batch, width], with a negative sentinel
/// in the proposal's final column for the bonus token. Use a width of one
/// for plain decoding. The publication limit has shape [batch, 1].
/// Only this prefix may advance the target draw stream. The trailing token
/// is pending, so the verified state advances by one fewer column.
pub fn publication_count(
    op: &mut OpBuilder<'_>,
    target: &Value,
    proposal: &Value,
    stop: &Value,
    remaining: &Value,
) -> Result<Value> {
    let matched = op.onnx("Equal", &[target.into(), proposal.into()], &[])?;
    let mismatch = op.unary("Not", &matched)?;
    let end = op.onnx("Or", &[(&mismatch).into(), stop.into()], &[])?;
    let end = op.cast(&end, DataType::Int64)?;
    let past = prefix(op, &end)?;
    let active = op.onnx("Equal", &[(&past).into(), Input::I64(0)], &[])?;
    let bit = op.cast(&active, DataType::Int64)?;
    let count = op.onnx(
        "ReduceSum",
        &[(&bit).into(), Input::Ints(&[-1])],
        &[("keepdims", Attribute::Int(1))],
    )?;
    op.onnx("Min", &[(&count).into(), remaining.into()], &[])
}
