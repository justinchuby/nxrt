//! Whole, single-row full-attention regions with one functional append.
use super::*;

/// A proven whole region. Inputs are named contiguous FP32 rows, with the
/// past pair supplied by a single logical history. No provider, store or
/// request identity is involved in this proof.
pub struct KvRowRegion {
    plan: KvPlan,
    nodes: Vec<NodeId>,
    past: [String; 2],
    step: [String; 2],
    queries: Vec<String>,
    heads: usize,
}

impl KvRowRegion {
    /// Probe a standard graph with caller-declared feedback, or an explicit
    /// graph with its own declarations. A valid but unsupported region returns
    /// None before any storage is accessed. Invalid explicit graphs are errors.
    pub fn probe(g: &Graph, feedback: Option<KvFeedback>) -> Result<Option<Self>, String> {
        let plan = if g.opset_import(DOMAIN).is_some() {
            if feedback.is_some() {
                return Err(error(
                    "explicit KV graph already declares its history, omit feedback",
                ));
            }
            inspect_kv(g)?
        } else {
            let Some(plan) = feedback.and_then(|f| recognize_kv(g, &[f])) else {
                return Ok(None);
            };
            plan
        };
        Ok(Self::closed(g, plan))
    }

    fn closed(g: &Graph, plan: KvPlan) -> Option<Self> {
        let [
            KvOp::Import { pair, .. },
            KvOp::Append { past, step, next },
            reads @ ..,
        ] = plan.operations()
        else {
            return None;
        };
        if pair != past
            || reads.is_empty()
            || !g.initializers().is_empty()
            || g.outputs().len() != reads.len() + 2
            || &g.outputs()[reads.len()..] != next
        {
            return None;
        }
        let name = |id: ValueId| g.value(id).name.clone();
        // Dynamic dimensions are checked again against the concrete row
        // geometry at bind time. Decline already incompatible static geometry.
        let mut widths = [None, None];
        for &input in g.inputs() {
            let dims = g.value(input).tensor_shape()?;
            if dims.len() != 4
                || dims[0].as_static().is_some_and(|n| n != 1)
                || (!past.contains(&input) && dims[2].as_static().is_some_and(|n| n != 1))
            {
                return None;
            }
            // Queries and keys share a contraction width. The value lane
            // determines each context row independently.
            let lane = usize::from(input == past[1] || input == step[1]);
            if let Some(d) = dims[3].as_static()
                && *widths[lane].get_or_insert(d) != d
            {
                return None;
            }
        }
        let mut queries = Vec::new();
        let mut heads = None;
        for &output in &g.outputs()[..reads.len()] {
            let query = reads.iter().find_map(|op| match op {
                KvOp::Attention {
                    state,
                    query,
                    mask: None,
                    output: y,
                } if state == next && *y == output => Some(*query),
                _ => None,
            })?;
            if !g.inputs().contains(&query) {
                return None;
            }
            let h = g.value(query).tensor_shape()?[1].as_static()?;
            if *heads.get_or_insert(h) != h {
                return None;
            }
            queries.push(name(query)?);
        }
        // No other computation, captures, extra inputs or observable results.
        let append_nodes = if g.opset_import(DOMAIN).is_some() {
            3
        } else if g.value(next[0]).producer() == g.value(next[1]).producer() {
            0
        } else {
            2
        };
        if g.num_nodes() != append_nodes + reads.len() || g.inputs().len() != 4 + queries.len() {
            return None;
        }
        // A projected operand with a coincidentally matching name must
        // never substitute for an input port.
        if !step.iter().all(|id| g.inputs().contains(id)) {
            return None;
        }
        let past = [name(past[0])?, name(past[1])?];
        let step = [name(step[0])?, name(step[1])?];
        let unique = past
            .iter()
            .chain(&step)
            .chain(&queries)
            .collect::<std::collections::HashSet<_>>();
        if unique.len() != g.inputs().len() {
            return None;
        }
        Some(Self {
            nodes: g.topological_order().ok()?,
            plan,
            past,
            step,
            queries,
            heads: heads?,
        })
    }

    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }
    pub fn plan(&self) -> &KvPlan {
        &self.plan
    }
    pub fn query_heads(&self) -> usize {
        self.heads
    }
    pub fn readers(&self) -> usize {
        self.queries.len()
    }

    /// Resolve the row ABI once before staging. Queries follow output order.
    pub fn bind<'a>(
        &'a self,
        prefix: usize,
        kv_heads: usize,
        key_width: usize,
        value_width: usize,
        inputs: &[(&str, &'a [f32])],
    ) -> Result<BoundKvRows<'a>, String> {
        let past = [key_width, value_width].map(|width| [1, kv_heads, prefix, width]);
        let step = [key_width, value_width].map(|width| [1, kv_heads, 1, width]);
        let query = [1, self.heads, 1, key_width];
        let context_len = self
            .heads
            .checked_mul(value_width)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(|| {
                error("FP32 context row exceeds addressable size, reduce head count or value width")
            })?;
        if inputs.len() != 2 + self.queries.len() {
            return Err(error(format!(
                "supply the two append rows and exactly {} query rows, received {} inputs",
                self.readers(),
                inputs.len()
            )));
        }
        let get = |name: &str| {
            inputs
                .iter()
                .find_map(|&(n, data)| (n == name).then_some(data))
        };
        self.plan.bind(|name| {
            let shape = if let Some(i) = self.past.iter().position(|n| n == name) {
                &past[i]
            } else {
                let shape = if let Some(i) = self.step.iter().position(|n| n == name) {
                    &step[i]
                } else {
                    &query
                };
                if get(name)?.len() != shape[1].checked_mul(shape[3])? {
                    return None;
                }
                shape
            };
            Some(Binding {
                dtype: DataType::Float32,
                shape,
                mask: None,
            })
        })?;
        let row =
            |name: &String| get(name).ok_or_else(|| error(format!("missing FP32 row {name:?}")));
        Ok(BoundKvRows {
            region: self,
            prefix,
            key_width,
            value_width,
            context_len,
            kv_heads,
            step: [row(&self.step[0])?, row(&self.step[1])?],
            queries: self.queries.iter().map(row).collect::<Result<_, _>>()?,
        })
    }
}

/// All slices borrow this invocation's checked inputs. Only the original
/// region can interpret its binding, even for another graph of equal shape.
pub struct BoundKvRows<'a> {
    region: &'a KvRowRegion,
    prefix: usize,
    kv_heads: usize,
    key_width: usize,
    value_width: usize,
    context_len: usize,
    step: [&'a [f32]; 2],
    queries: Vec<&'a [f32]>,
}
impl<'a> BoundKvRows<'a> {
    pub fn region(&self) -> &'a KvRowRegion {
        self.region
    }
    pub fn prefix(&self) -> usize {
        self.prefix
    }
    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }
    pub fn key_width(&self) -> usize {
        self.key_width
    }
    pub fn value_width(&self) -> usize {
        self.value_width
    }
    /// Number of FP32 elements in one reader's output.
    pub fn context_len(&self) -> usize {
        self.context_len
    }
    pub fn step(&self) -> [&'a [f32]; 2] {
        self.step
    }
    pub fn queries(&self) -> &[&'a [f32]] {
        &self.queries
    }
}
