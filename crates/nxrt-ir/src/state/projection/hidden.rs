//! Prove the batch and time axes of interleaved tensor programs.
//! The caller still executes the complete computation and checks its outputs.
use super::*;

pub(in crate::state) struct Origins {
    // Only contexts of admitted reads can introduce a history dependency.
    queries: HashMap<ValueId, ValueId>,
    pub(super) projected: HashMap<ValueId, ValueId>,
    hidden: HashMap<ValueId, ValueId>,
}

impl Origins {
    pub(in crate::state) fn new(ops: &[KvOp<KvSource>]) -> Self {
        let queries = ops
            .iter()
            .filter_map(|op| match *op {
                KvOp::Attention { output, query, .. } => Some((output, query)),
                _ => None,
            })
            .collect();
        Self {
            queries,
            projected: HashMap::new(),
            hidden: HashMap::new(),
        }
    }

    /// All paths through a pointwise join must preserve axes from the
    /// same concrete feed. Equal symbolic declarations alone cannot prove
    /// a broadcast safe. Cache only complete proofs and avoid recursion.
    pub(super) fn resolve(&mut self, g: &Graph, start: ValueId) -> Option<ValueId> {
        if let Some(&root) = self.hidden.get(&start) {
            return Some(root);
        }
        let mut pending = vec![start];
        let mut visited = HashSet::new();
        let mut origin = None;
        while let Some(id) = pending.pop() {
            if !visited.insert(id) {
                continue;
            }
            let v = g.value(id);
            let [b, t, i] = v.tensor_shape()?[..] else {
                return None;
            };
            let width = i.as_static()?;
            if width == 0 || v.tensor_dtype() != Some(DataType::Float32) || g.is_initializer(id) {
                return None;
            }
            let root = if let Some(&root) = self.hidden.get(&id) {
                root
            } else if v.is_graph_input() && v.producer().is_none() {
                id
            } else {
                let op = g.node(v.producer()?);
                if !standard_output(op, id) {
                    return None;
                }
                match (op.op_type.as_str(), op.inputs()) {
                    ("Reshape", _) => {
                        let (split, dims) = reshape(g, id, 3)?;
                        let [0, 0, n] = dims[..] else {
                            return None;
                        };
                        if usize::try_from(n).ok()? != width {
                            return None;
                        }
                        let context = swap_time_and_heads(g, split)?;
                        let query = *self.queries.get(&context)?;
                        let [batch, h, time, d] = g.value(context).tensor_shape()?[..] else {
                            return None;
                        };
                        if [batch, time] != [b, t]
                            || h.as_static()?.checked_mul(d.as_static()?)? != width
                        {
                            return None;
                        }
                        let [qb, qh, qt, _] = g.value(query).tensor_shape()?[..] else {
                            return None;
                        };
                        if [qb, qh, qt] != [b, h, t] {
                            return None;
                        }
                        *self.projected.get(&query)?
                    }
                    ("Gemm", _) => {
                        let (x, [batch, time, _]) = gemm_input(g, id, width)?;
                        if [batch, time] != [b, t] {
                            return None;
                        }
                        pending.push(x);
                        continue;
                    }
                    ("Add" | "Mul", [Some(x), Some(y)]) if op.attributes.is_empty() => {
                        for &src in [x, y] {
                            if let Some(w) = immutable(g, src) {
                                if w.dtype() != DataType::Float32 || w.dims() != [width] {
                                    return None;
                                }
                            } else {
                                if g.value(src).tensor_shape()? != v.tensor_shape()? {
                                    return None;
                                }
                                pending.push(src);
                            }
                        }
                        if immutable(g, *x).is_some() && immutable(g, *y).is_some() {
                            return None;
                        }
                        continue;
                    }
                    ("Relu" | "Sigmoid" | "Tanh", [Some(x)]) if op.attributes.is_empty() => {
                        if g.value(*x).tensor_shape()? != v.tensor_shape()? {
                            return None;
                        }
                        pending.push(*x);
                        continue;
                    }
                    _ => return None,
                }
            };
            if *origin.get_or_insert(root) != root {
                return None;
            }
        }
        let root = origin?;
        self.hidden.extend(visited.into_iter().map(|id| (id, root)));
        Some(root)
    }
}
