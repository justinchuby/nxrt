//! Portable categorical selection over the final axis of FP32 logits.
//! The caller supplies one uniform draw per row. Speculative executions
//! can thus discard a suffix without advancing a hidden random stream.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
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
        let distribution = self.distribution(op, logits)?;
        distribution.select(op, draw)
    }

    /// Verify deterministic proposal IDs under the target distribution.
    /// Both draws and the proposed indices have shape [..., 1]. Accept the
    /// proposal with its target mass. Otherwise draw from the distribution
    /// with just that ID removed. A proposal sampled from a nontrivial q
    /// would require a different verifier with q as an additional input.
    pub fn verify_deterministic(
        &self,
        op: &mut OpBuilder<'_>,
        logits: &Value,
        proposal: &Value,
        accept_draw: &Value,
        resample_draw: &Value,
    ) -> Result<Value> {
        let distribution = self.distribution(op, logits)?;
        let p = &distribution.probabilities;
        let (mass, rest) = if let Some(ids) = &distribution.ids {
            // A proposal may fall outside TopK. Its mass is then zero
            // and the residual equals the original target distribution.
            let proposed = op.onnx("Equal", &[ids.into(), proposal.into()], &[])?;
            let hit = op.onnx(
                "Where",
                &[(&proposed).into(), p.into(), Input::F32(0.)],
                &[],
            )?;
            let mass = op.onnx(
                "ReduceSum",
                &[(&hit).into(), Input::Ints(&[-1])],
                &[("keepdims", Attribute::Int(1))],
            )?;
            let rest = op.sub(p, &hit)?;
            (mass, rest)
        } else {
            let axis = [("axis", Attribute::Int(-1))];
            let mass = op.onnx("GatherElements", &[p.into(), proposal.into()], &axis)?;
            let zeros = op.sub(&mass, &mass)?;
            let rest = op.onnx(
                "ScatterElements",
                &[p.into(), proposal.into(), (&zeros).into()],
                &axis,
            )?;
            (mass, rest)
        };
        let accepted = op.onnx("Less", &[accept_draw.into(), (&mass).into()], &[])?;
        // Sum residual weights directly. Subtracting the proposal's mass
        // from one can lose the entire tail when that mass rounds to one.
        let total = op.onnx(
            "ReduceSum",
            &[(&rest).into(), Input::Ints(&[-1])],
            &[("keepdims", Attribute::Int(1))],
        )?;
        let empty = op.onnx("Equal", &[(&total).into(), Input::F32(0.)], &[])?;
        let divisor = op.onnx(
            "Where",
            &[(&empty).into(), Input::F32(1.), (&total).into()],
            &[],
        )?;
        let residual = op.onnx("Div", &[(&rest).into(), (&divisor).into()], &[])?;
        let bonus = Distribution {
            probabilities: residual,
            ids: distribution.ids,
        }
        .select(op, resample_draw)?;
        let keep = op.onnx("Or", &[(&empty).into(), (&accepted).into()], &[])?;
        op.onnx(
            "Where",
            &[(&keep).into(), proposal.into(), (&bonus).into()],
            &[],
        )
    }

    fn distribution(&self, op: &mut OpBuilder<'_>, logits: &Value) -> Result<Distribution> {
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
        let mut token_ids = None;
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
            // Restore token order on the retained axis. For a bounded
            // TopK the remaining filters and prefix scan touch only K values.
            if k < vocab {
                let sorted = op.onnx_multi(
                    "TopK",
                    2,
                    &[(&ids).into(), Input::Ints(&[k])],
                    &[
                        ("axis", Attribute::Int(-1)),
                        ("largest", Attribute::Int(0)),
                        ("sorted", Attribute::Int(1)),
                    ],
                )?;
                scores = op.onnx(
                    "GatherElements",
                    &[(&ranked).into(), (&sorted[1]).into()],
                    &[("axis", Attribute::Int(-1))],
                )?;
                token_ids = Some(sorted[0].clone());
            } else {
                scores = op.onnx(
                    "ScatterElements",
                    &[(&scores).into(), (&ids).into(), (&ranked).into()],
                    &[("axis", Attribute::Int(-1))],
                )?;
            }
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
        Ok(Distribution {
            probabilities: p,
            ids: token_ids,
        })
    }
}
struct Distribution {
    probabilities: Value,
    ids: Option<Value>,
}
impl Distribution {
    fn select(&self, op: &mut OpBuilder<'_>, draw: &Value) -> Result<Value> {
        let p = &self.probabilities;
        // Pick the last nonempty interval whose left edge is <= the draw.
        // This also assigns a rounding residue to the final valid token.
        let left = prefix(op, p)?;
        let started = op.onnx("LessOrEqual", &[(&left).into(), draw.into()], &[])?;
        let positive = op.onnx("Greater", &[p.into(), Input::F32(0.)], &[])?;
        let valid = op.onnx("And", &[(&started).into(), (&positive).into()], &[])?;
        let flags = op.cast(&valid, DataType::Float32)?;
        let index = argmax(op, &flags, true)?;
        if let Some(ids) = &self.ids {
            op.onnx(
                "GatherElements",
                &[ids.into(), (&index).into()],
                &[("axis", Attribute::Int(-1))],
            )
        } else {
            Ok(index)
        }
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
    // The negative sentinel guarantees at least one mismatch for
    // nonnegative token IDs. The first true bit is the final output slot.
    let flags = op.cast(&end, DataType::Float32)?;
    let last = greedy(op, &flags)?;
    let count = op.onnx("Add", &[(&last).into(), Input::I64(1)], &[])?;
    let shorter = op.onnx("Less", &[remaining.into(), (&count).into()], &[])?;
    op.onnx(
        "Where",
        &[(&shorter).into(), remaining.into(), (&count).into()],
        &[],
    )
}
