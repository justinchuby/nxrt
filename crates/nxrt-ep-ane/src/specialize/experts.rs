//! Recover a static token-by-choice layout from private index compaction.
//! The scatter covers every slot exactly once. For small banks, keep immutable
//! projections on device and select the output rows in TopK order. This avoids
//! dynamically gathering a full matrix for every (token, choice) pair.
use super::*;

pub(super) struct Experts {
    pub(super) inputs: [ValueId; 2],
    branches: Vec<Branch>,
    k: usize,
}

struct Branch {
    gate: ValueId,
    up: ValueId,
    down: ValueId,
    activation: nxrt_ir::NodeId,
}

struct Match<'a> {
    g: &'a Source<'a>,
    internal: HashSet<ValueId>,
}

impl<'a> Match<'a> {
    fn node(&mut self, id: ValueId, op: &str, dtype: DataType) -> Option<&'a Node> {
        let n = producer(self.g, id, op).ok()?;
        if self.g.value(id).dtype() != dtype
            || n.outputs() != [Some(id)]
            || self.g.value(id).is_graph_output()
        {
            return None;
        }
        self.internal.insert(id);
        Some(n)
    }
    fn plain<const N: usize>(
        &mut self,
        id: ValueId,
        op: &str,
        dtype: DataType,
    ) -> Option<[ValueId; N]> {
        let n = self.node(id, op, dtype)?;
        if !n.attributes.is_empty() {
            return None;
        }
        let [Some(first), ..] = n.inputs() else {
            return None;
        };
        if n.inputs().len() != N {
            return None;
        }
        let mut args = [*first; N];
        for (arg, slot) in args.iter_mut().zip(n.inputs()) {
            *arg = (*slot)?;
        }
        Some(args)
    }
    fn axis(&mut self, id: ValueId, op: &str, dtype: DataType, axis: i64) -> Option<ValueId> {
        let [x, a] = self.plain(id, op, dtype)?;
        (ints(self.g, a).ok()? == [axis]).then_some(x)
    }
    fn concat(&mut self, id: ValueId, dtype: DataType) -> Option<Vec<ValueId>> {
        let n = self.node(id, "Concat", dtype)?;
        (n.attributes.len() == 1 && n.attr("axis")?.as_int() == Some(0))
            .then(|| n.input_values().collect())
    }
    fn matrix(&mut self, out: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
        use DataType::*;
        let [x, t] = self.plain(out, "MatMul", Float32)?;
        let tr = self.node(t, "Transpose", Float32)?;
        let [Some(mut view)] = *tr.inputs() else {
            return None;
        };
        if tr.attributes.len() != 1 || tr.attr("perm")?.as_ints() != Some(&[0, 2, 1]) {
            return None;
        }
        if self
            .g
            .value(view)
            .producer()
            .is_some_and(|id| self.g.node(id).op_type == "Cast")
        {
            let cast = self.node(view, "Cast", Float32)?;
            if !casts_to_fp32(cast) {
                return None;
            }
            view = input(cast, 0).ok()?;
            if !reduced(self.g.value(view).dtype()) {
                return None;
            }
        }
        let dtype = self.g.value(view).dtype();
        if dtype != Float32 && !reduced(dtype) {
            return None;
        }
        let [bank, start, active, axis] = self.plain(view, "Slice", dtype)?;
        let raw = self.axis(bank, "Unsqueeze", dtype, 0)?;
        (self.g.is_constant_initializer(raw)
            && self.g.value(raw).dtype() == dtype
            && ints(self.g, start).ok()? == [0]
            && ints(self.g, axis).ok()? == [0])
        .then_some((x, raw, active))
    }
}

pub(super) fn detect(
    g: &Source,
    n: &Node,
    limits: &HashMap<ValueId, usize>,
    captured: &mut HashSet<ValueId>,
) -> Option<Experts> {
    use DataType::*;
    let ([Some(base), Some(order), Some(updates)], [Some(out)]) = (n.inputs(), n.outputs()) else {
        return None;
    };
    if !n.attributes.is_empty()
        || g.value(*base).dtype() != Float32
        || g.value(*out).dtype() != Float32
        || dims(g, *base).ok()? != dims(g, *out).ok()?
    {
        return None;
    }
    let mut m = Match {
        g,
        internal: HashSet::new(),
    };
    let cat = m.axis(*order, "Unsqueeze", Int64, 1)?;
    let positions = m.concat(cat, Int64)?;
    let outputs = m.concat(*updates, Float32)?;
    if positions.len() < 2
        || positions.len() != outputs.len()
        || positions.len() > movement::MAX_GATHER_ROWS
    {
        return None;
    }
    let mut branches = Vec::new();
    let mut shared = None;
    for (i, (slots, y)) in positions.iter().zip(outputs).enumerate() {
        let nz = m.axis(*slots, "Squeeze", Int64, 0)?;
        let [eq] = m.plain(nz, "NonZero", Int64)?;
        let [ids, index] = m.plain(eq, "Equal", Bool)?;
        if ints(g, index).ok()? != [i as i64] || limits.get(&ids) != Some(&positions.len()) {
            return None;
        }
        let flat = producer(g, ids, "Reshape").ok()?;
        let top = input(flat, 0).ok()?;
        let [rows, k] = dims(g, top).ok()?[..] else {
            return None;
        };
        if flat.inputs().len() != 2
            || !flat.attributes.is_empty()
            || producer(g, top, "TopK").ok()?.outputs().get(1) != Some(&Some(top))
            || dims(g, ids).ok()? != [rows.checked_mul(k)?]
        {
            return None;
        }
        let down = m.axis(y, "Squeeze", Float32, 1)?;
        let (product, down, active) = m.matrix(down)?;
        let activation = g.value(product).producer()?;
        let op = g.node(activation);
        nxrt_ir::standard_math::gated(op, g.effective_opset(op)?)?;
        let [Some(gate), Some(up)] = *m.node(product, &op.op_type, Float32)?.inputs() else {
            return None;
        };
        let (tokens, gate, a) = m.matrix(gate)?;
        let (other, up, b) = m.matrix(up)?;
        if tokens != other || a != active || b != active {
            return None;
        }
        let cast = m.node(active, "Cast", Int64)?;
        if !casts_to(cast, Int64) {
            return None;
        }
        let [count, zero] = m.plain(input(cast, 0).ok()?, "Greater", Bool)?;
        if m.plain(count, "Shape", Int64)? != [*slots] || ints(g, zero).ok()? != [0] {
            return None;
        }
        let gathered = m.axis(tokens, "Unsqueeze", Float32, 1)?;
        let [x, token_ids] = m.plain(gathered, "Gather", Float32)?;
        let [s, denom] = m.plain(token_ids, "Div", Int64)?;
        if s != *slots || ints(g, denom).ok()? != [k as i64] || g.value(x).dtype() != Float32 {
            return None;
        }
        let [hidden, width] = dims(g, gate).ok()?[..] else {
            return None;
        };
        let slots = rows.checked_mul(k)?;
        if dims(g, x).ok()? != [rows, width]
            || dims(g, *out).ok()? != [slots, width]
            || dims(g, up).ok()? != [hidden, width]
            || dims(g, down).ok()? != [width, hidden]
        {
            return None;
        }
        // Bound the extra dense work, not just the size of one matrix.
        // Three projections, at most 2^20 multiply-adds per projection
        // across all experts, at most four times the selected work.
        if positions.len() > 4 * k
            || rows
                .checked_mul(positions.len())?
                .checked_mul(hidden)?
                .checked_mul(width)?
                > 1 << 20
        {
            return None;
        }
        let signature = ([x, ids], k, hidden);
        if shared
            .replace(signature)
            .is_some_and(|prev| prev != signature)
        {
            return None;
        }
        branches.push(Branch {
            gate,
            up,
            down,
            activation,
        });
    }
    let (inputs, k, _) = shared?;
    // Every matched intermediate stays within this scatter. Do not relax
    // integer admission for a shared or externally observable index chain.
    if m.internal.contains(base)
        || m.internal.iter().any(|&v| {
            g.uses(v).iter().any(|&(user, _)| {
                user != n.id()
                    && !matches!(g.node(user).outputs(),[Some(out)] if m.internal.contains(out))
            })
        })
    {
        return None;
    }
    captured.extend(m.internal);
    Some(Experts {
        inputs,
        branches,
        k,
    })
}

impl Experts {
    pub(super) fn lower(
        &self,
        g: &Source,
        b: &Builder,
        x: &Tensor,
        ids: &Tensor,
    ) -> Result<Tensor> {
        let [rows, width] = x.shape()[..] else {
            return Err("expected flat expert rows".into());
        };
        let slots = rows
            .checked_mul(self.k)
            .ok_or("expert slot count overflow")?;
        if x.shape() != dims(g, self.inputs[0])? || ids.shape() != [slots] {
            return Err("expected flat routing slots".into());
        }
        let ids = b.reshape(ids, [rows, self.k, 1])?;
        let mut result = None;
        for (i, w) in self.branches.iter().enumerate() {
            let act = g.node(w.activation);
            let project = |id, values: &Tensor| -> Result<Tensor> {
                let matrix = projection::projection_constant(g, b, id, &dims(g, id)?, false)?;
                Ok(b.linear(values, &matrix, None)?)
            };
            let gate = project(w.gate, x)?;
            let up = project(w.up, x)?;
            let product = lower::op(
                b,
                act,
                g.effective_opset(act).unwrap_or(0),
                &[gate, up],
                true,
            )?;
            let y = b.reshape(&project(w.down, &product)?, [rows, 1, width])?;
            result = Some(if let Some(prev) = result {
                b.select(&b.not_equal(&ids, &scalar(b, i as f32)?)?, &prev, &y)?
            } else {
                y
            });
        }
        Ok(b.reshape(&result.ok_or("missing experts")?, [slots, width])?)
    }
}
