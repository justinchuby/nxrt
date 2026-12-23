//! Whole, single-row attention regions with one functional append.
use super::*;

/// Named, contiguous inputs for one append. Masks use canonical Boolean bytes
/// (0 hidden, 1 visible) over the post-append length, independent of capacity.
#[derive(Clone, Copy)]
pub struct KvRowInputs<'a> {
    pub rows: &'a [(&'a str, &'a [f32])],
    pub masks: &'a [(&'a str, &'a [u8])],
}

impl<'a> KvRowInputs<'a> {
    pub fn unmasked(rows: &'a [(&'a str, &'a [f32])]) -> Self {
        Self { rows, masks: &[] }
    }
}

struct Reader {
    query: String,
    mask: Option<String>,
}

/// A reader's visibility applies to every query head. Readers may share
/// a declared mask input. An absent mask means all positions are visible.
#[derive(Clone, Copy)]
pub struct KvQueryRow<'a> {
    pub values: &'a [f32],
    pub visibility: Option<&'a [u8]>,
}

/// A proven whole region. Inputs are FP32 rows and optional Bool masks, with the
/// past pair supplied by a single logical history. No provider, store or
/// request identity is involved in this proof.
pub struct KvRowRegion {
    plan: KvPlan,
    nodes: Vec<NodeId>,
    past: [String; 2],
    step: [String; 2],
    queries: Vec<Reader>,
    query_inputs: usize,
    mask_inputs: usize,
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
            KvOp::Import { state: source, .. },
            KvOp::Update {
                write: KvWrite::Append,
                past,
                step,
                next,
            },
            reads @ ..,
        ] = plan.operations()
        else {
            return None;
        };
        if source != past {
            return None;
        }
        let past = plan.tensor_pair(*past);
        let exports = plan.tensor_pair(*next);
        if past[0] == past[1]
            || reads.is_empty()
            || !g.initializers().is_empty()
            || g.outputs().len() != reads.len() + 2
            || g.outputs()[reads.len()..] != exports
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
            // Boolean inputs are proven mask ports below. Their final
            // extent is the post-append history length, never a head width.
            if g.value(input).tensor_dtype() == Some(DataType::Bool) {
                continue;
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
        let mut queries = Vec::with_capacity(reads.len());
        let mut heads = None;
        let mut query_ports = HashSet::new();
        let mut mask_ports = HashSet::new();
        for &output in &g.outputs()[..reads.len()] {
            let (query, mask) = reads.iter().find_map(|op| match op {
                KvOp::Attention {
                    state,
                    query,
                    mask,
                    output: y,
                } if state == next && *y == output => Some((*query, *mask)),
                _ => None,
            })?;
            if !g.inputs().contains(&query) || past.contains(&query) || step.contains(&query) {
                return None;
            }
            query_ports.insert(query);
            let mask = if let Some(id) = mask {
                if !g.inputs().contains(&id) {
                    return None;
                }
                mask_ports.insert(id);
                Some(name(id)?)
            } else {
                None
            };
            let h = g.value(query).tensor_shape()?[1].as_static()?;
            if *heads.get_or_insert(h) != h {
                return None;
            }
            queries.push(Reader {
                query: name(query)?,
                mask,
            });
        }
        // No other computation, captures, extra inputs or observable results.
        let append_nodes = if g.opset_import(DOMAIN).is_some() {
            3
        } else if g.value(exports[0]).producer() == g.value(exports[1]).producer() {
            0
        } else {
            2
        };
        if g.num_nodes() != append_nodes + reads.len()
            || g.inputs().len() != 4 + query_ports.len() + mask_ports.len()
        {
            return None;
        }
        // A projected operand with a coincidentally matching name must
        // never substitute for an input port.
        if step[0] == step[1]
            || !step
                .iter()
                .all(|id| g.inputs().contains(id) && !past.contains(id))
        {
            return None;
        }
        let past = [name(past[0])?, name(past[1])?];
        let step = [name(step[0])?, name(step[1])?];
        Some(Self {
            nodes: g.topological_order().ok()?,
            plan,
            past,
            step,
            queries,
            query_inputs: query_ports.len(),
            mask_inputs: mask_ports.len(),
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

    /// A provider that only implements unrestricted attention must decline
    /// before compilation whenever this count is nonzero.
    pub fn mask_inputs(&self) -> usize {
        self.mask_inputs
    }

    /// Resolve the row ABI once before staging. Queries follow output order.
    pub fn bind<'a>(
        &'a self,
        prefix: usize,
        kv_heads: usize,
        key_width: usize,
        value_width: usize,
        inputs: KvRowInputs<'a>,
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
        if inputs.rows.len() != 2 + self.query_inputs || inputs.masks.len() != self.mask_inputs {
            return Err(error(format!(
                "supply two append rows, {} queries and {} Boolean masks, received {} FP32 and {} Bool inputs",
                self.query_inputs,
                self.mask_inputs,
                inputs.rows.len(),
                inputs.masks.len()
            )));
        }
        let mask_shape = [
            1,
            1,
            1,
            prefix
                .checked_add(1)
                .ok_or_else(|| error("KV row length overflow, reduce prefix"))?,
        ];
        let get = |name: &str| {
            inputs
                .rows
                .iter()
                .find_map(|&(n, data)| (n == name).then_some(data))
        };
        let visibility = |name: &str| {
            inputs
                .masks
                .iter()
                .find_map(|&(n, data)| (n == name).then_some(data))
        };
        self.plan.bind(|name| {
            if let Some(mask) = visibility(name) {
                return Some(Binding {
                    dtype: DataType::Bool,
                    shape: &mask_shape,
                    data: Some(mask),
                });
            }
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
                data: None,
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
            queries: self
                .queries
                .iter()
                .map(|reader| {
                    let mask = reader
                        .mask
                        .as_deref()
                        .map(|name| {
                            visibility(name)
                                .ok_or_else(|| error(format!("missing Boolean mask {name:?}")))
                        })
                        .transpose()?;
                    Ok(KvQueryRow {
                        values: row(&reader.query)?,
                        visibility: mask,
                    })
                })
                .collect::<Result<_, String>>()?,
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
    queries: Vec<KvQueryRow<'a>>,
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
    pub fn queries(&self) -> &[KvQueryRow<'a>] {
        &self.queries
    }
}
