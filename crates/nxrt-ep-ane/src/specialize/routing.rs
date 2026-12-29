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

fn top(g: &Source, n: &Node, ascending: bool) -> Result<(ValueId, ValueId, usize, usize)> {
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
            "sorted" => a.as_int() == Some(1),
            "largest" => a.as_int() == Some(i64::from(!ascending)),
            _ => false,
        })
    {
        return Err("expected bounded sorted last-axis TopK".into());
    }
    Ok((*values, *indices, k, width))
}

// Require a full permutation, inclusive prefix and private intermediates.
// No dynamic index or partially overwritten destination can escape this region.
fn sorted_mass(g: &Source, n: &Node) -> Result<(ValueId, ValueId, ValueId)> {
    let (values, indices, k, width) = top(g, n, true)?;
    let x = input(n, 0)?;
    let shape = dims(g, x)?;
    let last = |a: i64| a == -1 || a == shape.len() as i64 - 1;
    let user = |id: ValueId, slot: u32| -> Result<&Node> {
        let [(next, s)] = g.uses(id)[..] else {
            return Err("expected a single sorted prefix use".into());
        };
        if slot != s || g.value(id).is_graph_output() {
            return Err("expected private sorted prefix".into());
        }
        Ok(g.node(next))
    };
    let sum = user(values, 0)?;
    let scatter = user(indices, 1)?;
    let ([Some(prefix)], [Some(out)]) = (sum.outputs(), scatter.outputs()) else {
        return Err("invalid sorted prefix outputs".into());
    };
    // The reduction order changes. Restrict the rewrite to nonnegative,
    // normalized rows so cancellation cannot corrupt a prefix.
    let softmax = producer(g, x, "Softmax")?;
    if !softmax
        .attr("axis")
        .map_or(Some(-1), |a| a.as_int())
        .is_some_and(last)
        || k != width
        || shape.len() > 4
        || nxrt_ir::checked_numel(&shape).is_none_or(|n| n.saturating_mul(width) > 1 << 20)
        || sum.op_type != "CumSum"
        || !sum.attributes.is_empty()
        || sum.inputs().len() != 2
        || !matches!(ints(g, input(sum, 1)?)?[..], [axis] if last(axis))
        || scatter.op_type != "ScatterElements"
        || scatter.inputs() != [Some(x), Some(indices), Some(*prefix)]
        || scatter.attributes.len() != 1
        || !scatter
            .attr("axis")
            .and_then(|a| a.as_int())
            .is_some_and(last)
        || user(*prefix, 2)?.id() != scatter.id()
        || g.value(*prefix).dtype() != DataType::Float32
        || g.value(*out).dtype() != DataType::Float32
        || dims(g, *prefix)? != shape
        || dims(g, *out)? != shape
    {
        return Err(
            "expected bounded full ascending TopK, inclusive CumSum and last-axis scatter".into(),
        );
    }
    Ok((*out, x, indices))
}

pub(super) fn mass(b: &Builder, x: &Tensor, shape: &[usize]) -> Result<Tensor> {
    if x.shape() != shape {
        return Err("unsupported tiled prefix input".into());
    }
    let (&width, outer) = shape.split_last().ok_or("scalar probability row")?;
    let rows = nxrt_ir::checked_numel(outer).ok_or("prefix row count overflow")?;
    let a = b.reshape(x, [rows, width, 1])?;
    let v = b.reshape(x, [rows, 1, width])?;
    // Column j contributes to i if it sorts earlier, or ties at j <= i.
    let tie = embed(
        b,
        &[1, width, width],
        (0..width * width).map(|k| f32::from(k % width <= k / width)),
    )?;
    let strict = b.less_than(&v, &a)?;
    let inclusive = b.greater_than_or_equal_to(&a, &v)?;
    let earlier = b.select(&inclusive, &b.multiplication(&tie, &v)?, &scalar(b, 0.)?)?;
    let terms = b.select(&strict, &v, &earlier)?;
    reshape(b, &b.reduction_sum(&terms, &[2])?, shape)
}

pub(super) fn bounds(
    g: &Source,
    order: &[nxrt_ir::NodeId],
    regions: &mut HashMap<ValueId, Region>,
    captured: &mut HashSet<ValueId>,
) -> Result<HashMap<ValueId, usize>> {
    let mut limits = HashMap::new();
    let mut expert_values = HashSet::new();
    if !order.iter().any(|&id| g.node(id).op_type == "TopK") {
        return Ok(limits);
    }
    for &id in order {
        let n = g.node(id);
        if n.op_type == "TopK" {
            if n.attr("largest").and_then(|a| a.as_int()) == Some(0) {
                let (out, x, indices) = sorted_mass(g, n)?;
                regions.insert(out, Region::SortedMass(x));
                captured.insert(indices);
                continue;
            }
            let (_, indices, _, width) = top(g, n, false)?;
            limits.insert(indices, width);
            continue;
        }
        let [Some(out)] = n.outputs() else { continue };
        if n.op_type == "ScatterND"
            && let Some(experts) = experts::detect(g, n, &limits, &mut expert_values)
        {
            regions.insert(*out, Region::Experts(experts));
        }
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
                ("Equal", 0) => matches!(n.outputs(),[Some(v)] if expert_values.contains(v)),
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
    captured.extend(expert_values);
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
        let (values, indices, k, _) = top(self.g, n, false)?;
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
