//! Private routing indices stay exact through FP16 arithmetic and UInt16 gathers.
use super::*;
use movement::MAX_GATHER_ROWS;

pub(super) fn range(g: &Source, n: &Node, out: ValueId) -> Result<Vec<f32>> {
    let [Some(a), Some(z), Some(d)] = *n.inputs() else {
        return Err("expected Range scalars".into());
    };
    let read = |v| -> Result<i64> {
        if !dims(g, v)?.is_empty() {
            return Err("Range requires scalars".into());
        }
        Ok(ints(g, v)?[0])
    };
    let (a, z, d) = (read(a)?, read(z)?, read(d)?);
    let len = nxrt_ir::range::integer_len(a, z, d)?;
    if !n.attributes.is_empty()
        || a < 0
        || d <= 0
        || z > MAX_GATHER_ROWS as i64
        || dims(g, out)? != [len]
    {
        return Err("unsupported routing range".into());
    }
    Ok((a..z).step_by(d as usize).map(|x| x as f32).collect())
}

fn top(g: &Source, n: &Node) -> Result<(ValueId, ValueId, usize, usize)> {
    let ([Some(x), Some(count)], [Some(values), Some(indices)]) = (n.inputs(), n.outputs()) else {
        return Err("invalid TopK signature".into());
    };
    let mut shape = dims(g, *x)?;
    let rank = shape.len();
    let last = shape.last_mut().ok_or("scalar TopK")?;
    let width = *last;
    let k = usize::try_from(*ints(g, *count)?.first().ok_or("missing K")?)?;
    *last = k;
    if width > MAX_GATHER_ROWS
        || !(1..=width).contains(&k)
        || dims(g, *count)? != [1]
        || g.value(*x).dtype() != DataType::Float32
        || g.value(*values).dtype() != DataType::Float32
        || g.value(*indices).dtype() != DataType::Int64
        || dims(g, *indices)? != shape
        || dims(g, *values)? != shape
        || !n.attributes.iter().all(|(name, a)| match name.as_str() {
            "axis" => a.as_int().is_some_and(|v| v == -1 || v == rank as i64 - 1),
            "sorted" | "largest" => a.as_int() == Some(1),
            _ => false,
        })
    {
        return Err("expected bounded descending last-axis TopK".into());
    }
    Ok((*values, *indices, k, width))
}

pub(super) fn bounds(g: &Source, order: &[nxrt_ir::NodeId]) -> Result<HashMap<ValueId, usize>> {
    let mut limits = HashMap::new();
    if !order.iter().any(|&id| g.node(id).op_type == "TopK") {
        return Ok(limits);
    }
    for &id in order {
        let n = g.node(id);
        if n.op_type == "TopK" {
            let (_, indices, _, width) = top(g, n)?;
            limits.insert(indices, width);
            continue;
        }
        let [Some(out)] = n.outputs() else { continue };
        if g.value(*out).dtype() != DataType::Int64 {
            continue;
        }
        let limit = match n.op_type.as_str() {
            "Range" => range(g, n, *out)
                .ok()
                .and_then(|r| r.last().map(|&v| v as usize + 1)),
            "Reshape" | "Transpose" => limits.get(&input(n, 0)?).copied(),
            "Add" => limits
                .get(&input(n, 0)?)
                .zip(limits.get(&input(n, 1)?))
                .map(|(a, b)| a + b - 1),
            _ => None,
        };
        if let Some(l) = limit.filter(|&l| l <= MAX_GATHER_ROWS) {
            limits.insert(*out, l);
        }
    }
    for (&id, &limit) in &limits {
        if g.value(id).is_graph_output() {
            return Err("routing indices must stay private".into());
        }
        for (node, slot) in g.uses(id) {
            let n = g.node(node);
            let valid = match (n.op_type.as_str(), slot) {
                ("Reshape" | "Transpose", 0) | ("Add", 0 | 1) => {
                    matches!(n.outputs(),[Some(v)] if limits.contains_key(v))
                }
                ("Gather" | "ScatterND", 1) => dims(g, input(n, 0)?)?
                    .first()
                    .is_some_and(|rows| (limit..=MAX_GATHER_ROWS).contains(rows)),
                _ => false,
            };
            if !valid {
                return Err("unbounded routing index use".into());
            }
        }
    }
    Ok(limits)
}

pub(super) fn zeros(g: &Source, b: &Builder, n: &Node, out: ValueId) -> Result<Tensor> {
    let shape = dims(g, out)?;
    if n.inputs().len() != 1
        || !n.attributes.is_empty()
        || g.value(out).dtype() != DataType::Float32
        || dims(g, input(n, 0)?)? != [shape.len()]
        || !ints(g, input(n, 0)?)?
            .into_iter()
            .eq(shape.iter().map(|&v| v as i64))
        || shape.iter().product::<usize>() > MAX_GATHER_ROWS
    {
        return Err("expected small default zero tensor".into());
    }
    embed(b, &shape, std::iter::repeat_n(0., shape.iter().product()))
}

impl Compiler<'_> {
    pub(super) fn top_k(&mut self, n: &Node) -> Result<()> {
        let (values, indices, k, _) = top(self.g, n)?;
        let x = self.value(input(n, 0)?)?;
        if x.shape() != dims(self.g, input(n, 0)?)? {
            return Err("tiled TopK".into());
        }
        let (v, i) = self.b.top_k(&x, k, -1)?;
        self.values.insert(values, v);
        self.values
            .insert(indices, self.b.cast(&i, ane::DataType::Float16)?);
        Ok(())
    }
    pub(super) fn route(&mut self, n: &Node) -> Result<Tensor> {
        let x = self.value(input(n, 0)?)?;
        let ids = self.value(input(n, 1)?)?;
        let shape = dims(self.g, input(n, 0)?)?;
        if x.shape() != shape
            || !(1..=2).contains(&shape.len())
            || self.g.value(input(n, 0)?).dtype() != DataType::Float32
        {
            return Err("expected row table".into());
        }
        let b = &self.b;
        if n.op_type == "Gather"
            && n.inputs().len() == 2
            && n.attributes
                .iter()
                .all(|(k, a)| k == "axis" && a.as_int() == Some(0))
            && ids.shape().len() == 1
        {
            let i = b.cast(&ids, ane::DataType::UInt16)?;
            return Ok(if shape.len() == 1 {
                b.gather(&x, &i, 0)?
            } else {
                b.transpose(&b.gather(&b.transpose(&x, [1, 0])?, &i, 1)?, [1, 0])?
            });
        }
        let [m, 1] = ids.shape()[..] else {
            return Err("expected row indices".into());
        };
        let rows = shape[0];
        let width = shape.get(1).copied().unwrap_or(1);
        if n.op_type != "ScatterND"
            || n.inputs().len() != 3
            || n.attributes.len() != 1
            || n.attr("reduction").and_then(|a| a.as_str()) != Some("add")
            || self.g.value(input(n, 2)?).dtype() != DataType::Float32
            || rows.saturating_mul(m).saturating_mul(width) > 1 << 20
        {
            return Err("expected small additive row scatter".into());
        }
        let updates = self.value(input(n, 2)?)?;
        let mut expected = shape.clone();
        expected[0] = m;
        if updates.shape() != expected {
            return Err("invalid row updates".into());
        }
        // Select before summing so repeated indices accumulate and unrelated NaNs stay isolated.
        let b = &self.b;
        let row = embed(b, &[rows, 1, 1], (0..rows).map(|v| v as f32))?;
        let skip = b.not_equal(&row, &b.reshape(&ids, [1, m, 1])?)?;
        let selected = b.select(&skip, &scalar(b, 0.)?, &b.reshape(&updates, [1, m, width])?)?;
        let sum = b.reduction_sum(&selected, &[1])?;
        Ok(b.addition(&x, &reshape(b, &sum, &shape)?)?)
    }
}
