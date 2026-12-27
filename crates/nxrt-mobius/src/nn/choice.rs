//! Expert-choice routing. Each expert selects its own fixed number of
//! tokens per batch row. A token can receive multiple contributions or none.
use super::{routed::topk_descending, *};

pub struct ExpertChoice {
    pub router: Linear,
    /// Original expert-major matrices [experts, hidden, 2 * intermediate].
    pub gate_up: Parameter,
    pub down: Parameter,
    pub capacity: usize,
    pub sigmoid: bool,
    pub scale: f32,
}

fn accumulate(
    op: &mut OpBuilder<'_>,
    base: &Value,
    indices: &Value,
    updates: &Value,
) -> Result<Value> {
    op.onnx(
        "ScatterND",
        &[base.into(), indices.into(), updates.into()],
        &[("reduction", Attribute::String(b"add".to_vec()))],
    )
}

impl ExpertChoice {
    pub fn add_to(
        &self,
        op: &mut OpBuilder<'_>,
        router_input: Value,
        input: &Value,
        shared: &Value,
    ) -> Result<Value> {
        let info = op
            .type_info(input)?
            .ok_or_else(|| invalid("expected static expert input"))?;
        let [batch, tokens, hidden] = info.shape.as_slice() else {
            return Err(invalid("expected batch, tokens, hidden"));
        };
        let dim = |x: Option<i64>| {
            x.filter(|&n| n > 0)
                .ok_or_else(|| invalid("expected positive static expert dimensions"))
        };
        let (b, n, d) = (
            dim(batch.as_const())?,
            dim(tokens.as_const())?,
            dim(hidden.as_const())?,
        );
        let [e, f, width] = self.down.binding().logical_shape.as_slice() else {
            return Err(invalid("expected expert down matrices"));
        };
        let (e, f) = (*e, *f);
        if e == 0
            || f == 0
            || *width != d as usize
            || self.router.output_width() != e
            || f > usize::MAX / 2
            || self.gate_up.binding().logical_shape != [e, *width, 2 * f]
            || !(1..=n as usize).contains(&self.capacity)
            || !self.scale.is_finite()
        {
            return Err(invalid("invalid expert choice geometry, capacity or scale"));
        }
        let count = b
            .checked_mul(n)
            .ok_or_else(|| invalid("expert token count overflow"))?;
        let logits = self.router.forward(op, router_input)?;
        let scores = if self.sigmoid {
            op.unary("Sigmoid", &logits)?
        } else {
            op.onnx(
                "Softmax",
                &[(&logits).into()],
                &[("axis", Attribute::Int(-1))],
            )?
        };
        let scores = op.transpose(&scores, &[0, 2, 1])?;
        let [weights, ids] = topk_descending(op, &scores, self.capacity as i64)?;
        let offsets = op.onnx(
            "Range",
            &[Input::I64(0), Input::I64(count), Input::I64(n)],
            &[],
        )?;
        let offsets = op.reshape_to(&offsets, &[b, 1, 1])?;
        let ids = op.add(&ids, &offsets)?;
        let ids = op.transpose(&ids, &[1, 0, 2])?;
        let ids = op.reshape_to(&ids, &[-1])?;
        let indices = op.reshape_to(&ids, &[-1, 1])?;
        let weights = op.transpose(&weights, &[1, 0, 2])?;
        let weights = op.reshape_to(&weights, &[-1])?;
        let blank = zeros(op, Input::Ints(&[count]), DataType::Float32)?;
        let sums = accumulate(op, &blank, &indices, &weights)?;
        let sums = op.onnx("Gather", &[(&sums).into(), (&ids).into()], &[])?;
        let denom = op.onnx("Add", &[(&sums).into(), Input::F32(1e-12)], &[])?;
        let weights = op.onnx("Div", &[(&weights).into(), (&denom).into()], &[])?;
        let weights = op.onnx("Mul", &[(&weights).into(), Input::F32(self.scale)], &[])?;
        let weights = op.reshape_to(&weights, &[-1, 1])?;

        // Gather selected activations, never replicate the expert bank per token.
        let flat = op.reshape_to(input, &[count, d])?;
        let selected = op.onnx("Gather", &[(&flat).into(), (&ids).into()], &[])?;
        let selected = op.reshape_to(&selected, &[e as i64, b * self.capacity as i64, d])?;
        // These are batches of distinct matrices. Gemm requires a rank-two B.
        let gate_up = read_parameter(op, &self.gate_up, DataType::Float32)?;
        let y = op.onnx("MatMul", &[(&selected).into(), (&gate_up).into()], &[])?;
        let [gate, up] = split_last(op, &y, &[f; 2])?
            .try_into()
            .map_err(|_| invalid("expected gate and up"))?;
        let y = Activation::Silu.gated(op, gate, up)?;
        let down = read_parameter(op, &self.down, DataType::Float32)?;
        let y = op.onnx("MatMul", &[(&y).into(), (&down).into()], &[])?;
        let y = op.reshape_to(&y, &[-1, d])?;
        let updates = op.mul(&y, &weights)?;
        let shared = op.reshape_to(shared, &[count, d])?;
        let out = accumulate(op, &shared, &indices, &updates)?;
        op.reshape_to(&out, &[b, n, d])
    }
}
