use super::*;

/// Validated portable logical operations and their binding requirements.
/// IDs refer to this plan's source graph only. It carries no mutable history.
#[derive(Debug)]
pub struct KvPlan {
    pub(super) ops: Vec<KvOp>,
    ports: HashMap<ValueId, Port>,
}

#[derive(Debug)]
struct Port {
    name: String,
    dtype: DataType,
    shape: [Dim; 4],
    input: bool,
}

/// A borrowed tensor binding. Only a Boolean visibility mask needs host data.
pub struct Binding<'a> {
    pub dtype: DataType,
    pub shape: &'a [usize],
    pub mask: Option<&'a [u8]>,
}

impl KvPlan {
    pub fn operations(&self) -> &[KvOp] {
        &self.ops
    }

    pub(super) fn new(g: &Graph, ops: Vec<KvOp>) -> Result<Self, String> {
        let mut ports = HashMap::new();
        let mut names = HashSet::new();
        for &id in g.inputs() {
            let name = g
                .value(id)
                .name
                .as_deref()
                .ok_or_else(|| error(format!("unnamed input {id:?}")))?;
            if name.is_empty() || !names.insert(name) {
                return Err(error(format!("ambiguous graph input {name:?}")));
            }
        }
        let mut add = |id: ValueId, dtype: DataType, input: bool| -> Result<(), String> {
            let v = g
                .try_value(id)
                .ok_or_else(|| error(format!("unknown KV operand {id:?}")))?;
            if v.tensor_dtype() != Some(dtype)
                || input != v.is_graph_input()
                || g.is_initializer(id)
            {
                return Err(error(format!(
                    "{id:?} expected a {dtype:?} {} tensor",
                    if input { "caller-supplied" } else { "produced" }
                )));
            }
            let shape = v
                .tensor_shape()
                .and_then(|s| s.as_slice().try_into().ok())
                .ok_or_else(|| error(format!("{id:?} requires known rank 4")))?;
            ports.insert(
                id,
                Port {
                    name: v.name.clone().unwrap_or_default(),
                    shape,
                    dtype,
                    input,
                },
            );
            Ok(())
        };
        for &op in &ops {
            match op {
                KvOp::Import { pair, .. } => {
                    for id in pair {
                        add(id, DataType::Float32, true)?;
                    }
                }
                KvOp::Append { step, next, .. } => {
                    for id in step {
                        add(id, DataType::Float32, true)?;
                    }
                    for id in next {
                        add(id, DataType::Float32, false)?;
                    }
                }
                KvOp::Attention {
                    query,
                    mask,
                    output,
                    ..
                } => {
                    add(query, DataType::Float32, true)?;
                    if let Some(mask) = mask {
                        add(mask, DataType::Bool, true)?;
                    }
                    add(output, DataType::Float32, false)?;
                }
            }
        }
        let plan = Self { ops, ports };
        plan.check(|_| None, false)?;
        Ok(plan)
    }

    /// Resolve dynamic lengths, GQA geometry and mask visibility before a
    /// provider sees any inputs. Never infer a request identity from its shape.
    pub fn bind<'a>(&self, inputs: impl Fn(&str) -> Option<Binding<'a>>) -> Result<(), String> {
        self.check(inputs, true)
    }

    fn check<'a>(
        &self,
        inputs: impl Fn(&str) -> Option<Binding<'a>>,
        bound: bool,
    ) -> Result<(), String> {
        type Shape = [Option<usize>; 4];
        let mut facts = HashMap::new();
        let mut symbols = HashMap::new();
        let mut masks = HashMap::new();
        for (&id, p) in &self.ports {
            let mut shape = p.shape.map(Dim::as_static);
            if bound && p.input {
                let feed = inputs(&p.name)
                    .ok_or_else(|| error(format!("missing binding for {:?}", p.name)))?;
                if feed.dtype != p.dtype || feed.shape.len() != 4 {
                    return Err(error(format!(
                        "{:?} requires rank-4 {:?}, got {:?} {:?}",
                        p.name, p.dtype, feed.dtype, feed.shape
                    )));
                }
                for (i, &extent) in feed.shape.iter().enumerate() {
                    let matches = match p.shape[i] {
                        Dim::Static(n) => n == extent,
                        Dim::Symbolic(s) => *symbols.entry(s).or_insert(extent) == extent,
                    };
                    if !matches {
                        return Err(error(format!(
                            "binding {:?} axis {i} violates declared dimension {:?}, got {extent}",
                            p.name, p.shape[i]
                        )));
                    }
                    shape[i] = Some(extent);
                }
                if p.dtype == DataType::Bool {
                    masks.insert(
                        id,
                        feed.mask.ok_or_else(|| {
                            error(format!("mask {:?} needs readable Boolean data", p.name))
                        })?,
                    );
                }
            }
            facts.insert(id, shape);
        }
        let agree = |a: Option<usize>, b: Option<usize>| a.is_none() || b.is_none() || a == b;
        let pair = |ids: Pair, facts: &HashMap<ValueId, Shape>| -> Result<(Shape, Shape), String> {
            let (k, v) = (facts[&ids[0]], facts[&ids[1]]);
            if !(0..3).all(|i| agree(k[i], v[i])) || [k[0], k[1], k[3], v[3]].contains(&Some(0)) {
                return Err(error(format!(
                    "K/V {ids:?} require equal B,H,L and positive B,H,D,Dv; got {k:?}, {v:?}"
                )));
            }
            Ok((k, v))
        };
        let mut caps = HashMap::new();
        for &op in &self.ops {
            match op {
                KvOp::Import {
                    pair: ids,
                    capacity,
                } => {
                    let (k, _) = pair(ids, &facts)?;
                    if ids[0] == ids[1]
                        || k[2].is_some_and(|len| len > capacity)
                        || caps.insert(ids, capacity).is_some()
                    {
                        return Err(error(format!(
                            "KVImport {ids:?} needs distinct ports, a unique version and length <= capacity {capacity}"
                        )));
                    }
                }
                KvOp::Append { past, step, next } => {
                    let capacity = caps[&past];
                    let (k, v) = pair(past, &facts)?;
                    let (nk, nv) = pair(step, &facts)?;
                    if nk[2] == Some(0)
                        || nk[2].is_some_and(|t| t > capacity)
                        || ![0, 1, 3]
                            .iter()
                            .all(|&i| agree(k[i], nk[i]) && agree(v[i], nv[i]))
                    {
                        return Err(error(format!(
                            "KVAppend {step:?} must match {past:?} with 1..={capacity} new rows"
                        )));
                    }
                    let length = match (k[2], nk[2]) {
                        (Some(p), Some(t)) => {
                            let end = p.checked_add(t).filter(|&end| end <= capacity)
                                .ok_or_else(|| error(format!(
                                    "KVAppend {next:?} length {p}+{t} exceeds capacity {capacity}"
                                )))?;
                            Some(end)
                        }
                        _ => None,
                    };
                    for (id, mut expected) in [(next[0], k), (next[1], v)] {
                        expected[2] = length;
                        verify(id, &self.ports[&id], expected, &mut symbols)?;
                        facts.insert(id, expected);
                    }
                    caps.insert(next, capacity);
                }
                KvOp::Attention {
                    state,
                    query,
                    mask,
                    output,
                } => {
                    let (k, v) = pair(state, &facts)?;
                    let q = facts[&query];
                    if q.contains(&Some(0))
                        || k[2] == Some(0)
                        || !agree(q[0], k[0])
                        || !agree(q[3], k[3])
                        || matches!((q[1],k[1]),(Some(hq),Some(hk)) if hq%hk!=0)
                    {
                        return Err(error(format!(
                            "KVAttention {query:?} {q:?} requires compatible nonempty KV {k:?} and grouped heads"
                        )));
                    }
                    verify(
                        output,
                        &self.ports[&output],
                        [q[0], q[1], q[2], v[3]],
                        &mut symbols,
                    )?;
                    if let Some(id) = mask {
                        let expected = [q[0], Some(1), q[2], k[2]];
                        verify(id, &self.ports[&id], expected, &mut symbols)?;
                        if bound {
                            let mask = masks[&id];
                            let Some(width) = k[2] else {
                                return Err(error("unresolved mask extent"));
                            };
                            if !facts[&id].iter().zip(expected).all(|(&a, b)| a == b)
                                || expected
                                    .into_iter()
                                    .try_fold(1usize, |n, v| n.checked_mul(v?))
                                    != Some(mask.len())
                                || mask
                                    .chunks_exact(width)
                                    .any(|row| !row.contains(&1) || row.iter().any(|&x| x > 1))
                            {
                                return Err(error(format!(
                                    "KVAttention {id:?} requires Boolean [B,1,U,L] with at least one visible key per row"
                                )));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn verify(
    id: ValueId,
    port: &Port,
    expected: [Option<usize>; 4],
    symbols: &mut HashMap<crate::SymbolId, usize>,
) -> Result<(), String> {
    for (axis, extent) in expected.into_iter().enumerate() {
        let Some(extent) = extent else { continue };
        let declared = match port.shape[axis] {
            Dim::Static(n) => n,
            Dim::Symbolic(s) => *symbols.entry(s).or_insert(extent),
        };
        if declared != extent {
            return Err(error(format!(
                "tensor {id:?} axis {axis} requires extent {extent}, declared {declared}"
            )));
        }
    }
    Ok(())
}
