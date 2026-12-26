//! Single-row attention over an input history or a functional append.
mod group;
mod schedule;
pub use schedule::KvRowWave;
mod stage;
mod wiring;
use super::*;
pub use stage::KvTensorStage;
use std::sync::Arc;
pub use wiring::{KvRowField, KvRowOperand, KvRowPartition, KvRowWiring};

/// Named, contiguous inputs for a row program. Masks use canonical Boolean bytes
/// (0 hidden, 1 visible) over the observed length, independent of capacity.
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

enum History {
    Native(ValueId),
    Tensors([String; 2]),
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
    plan: Arc<KvPlan>,
    nodes: Vec<NodeId>,
    past: History,
    step: Option<[String; 2]>,
    queries: Vec<Reader>,
    query_inputs: usize,
    mask_inputs: usize,
    heads: usize,
    fields: Vec<KvRowField>,
    dynamic: bool,
}

impl KvRowRegion {
    /// Probe an external tensor graph with an explicit caller binding.
    pub fn probe(g: &Graph, binding: KvBinding) -> Option<Self> {
        Self::closed(g, Arc::new(recognize_kv(g, &[binding])?))
    }

    /// Validate graph-level state before offering the original region to an EP.
    pub fn native(g: &Graph, input: NativeKvInput) -> Result<Option<Self>, String> {
        Ok(Self::admitted(g, &inspect_native(g, &[input])?))
    }

    pub(super) fn admitted(g: &Graph, plan: &NativeStatePlan) -> Option<Self> {
        if !plan.bundle_ops().is_empty() {
            return None;
        }
        Self::closed(g, plan.kv.clone()?)
    }

    fn closed(g: &Graph, plan: Arc<KvPlan>) -> Option<Self> {
        if !g.initializers().is_empty() {
            return None;
        }
        Self::prove(
            g,
            plan,
            g.inputs(),
            g.outputs(),
            g.topological_order().ok()?,
            Vec::new(),
        )
    }

    fn prove(
        g: &Graph,
        plan: Arc<KvPlan>,
        inputs: &[ValueId],
        outputs: &[ValueId],
        nodes: Vec<NodeId>,
        fields: Vec<KvRowField>,
    ) -> Option<Self> {
        let mut dynamic = false;
        let [KvOp::Import { state: root, .. }, tail @ ..] = plan.operations() else {
            return None;
        };
        let source = plan.source(*root);
        let past = source.ports();
        let (observed, step, reads) = match tail {
            [
                KvOp::Update {
                    write: KvWrite::Append,
                    past,
                    step,
                    next,
                },
                reads @ ..,
            ] if past == root => (next, Some(step), reads),
            [KvOp::Attention { .. }, ..] => (root, None, tail),
            _ => return None,
        };
        let successor = step.map(|_| plan.source(*observed));
        let exports = successor.as_ref().map_or(&[][..], KvSource::ports);
        if reads.is_empty()
            || !g.sparse_initializers().is_empty()
            || outputs.len() != reads.len() + exports.len()
            || !outputs.ends_with(exports)
        {
            return None;
        }
        let name = |id: ValueId| g.value(id).name.clone();
        // Dynamic dimensions are checked again against the concrete row
        // geometry at bind time. Decline already incompatible static geometry.
        let mut widths = [None, None];
        for &input in inputs {
            if matches!(source,KvSource::Native(id) if input == id) {
                continue;
            }
            let dims = g.value(input).tensor_shape()?;
            if dims.len() != 4
                || dims[0].as_static().is_some_and(|n| n != 1)
                || (!past.contains(&input) && dims[2].as_static().is_some_and(|n| n != 1))
            {
                return None;
            }
            dynamic |= !dims[0].is_static() || (!past.contains(&input) && !dims[2].is_static());
            // Boolean inputs are proven mask ports below. Their final
            // extent is the post-append history length, never a head width.
            if g.value(input).tensor_dtype() == Some(DataType::Bool) {
                continue;
            }
            // Queries and keys share a contraction width. The value lane
            // determines each context row independently.
            let lane =
                usize::from(past.get(1) == Some(&input) || step.is_some_and(|s| input == s[1]));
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
        for &output in &outputs[..reads.len()] {
            let (query, mask) = reads.iter().find_map(|op| match op {
                KvOp::Attention {
                    state,
                    query,
                    mask,
                    output: y,
                } if state == observed && *y == output => Some((*query, *mask)),
                _ => None,
            })?;
            if !inputs.contains(&query)
                || past.contains(&query)
                || step.is_some_and(|s| s.contains(&query))
            {
                return None;
            }
            query_ports.insert(query);
            let mask = if let Some(id) = mask {
                if !inputs.contains(&id) {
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
        let append_nodes = match successor {
            None => 0,
            Some(KvSource::Native(_)) => 1,
            Some(KvSource::Tensors([k, v])) if g.value(k).producer() == g.value(v).producer() => 0,
            Some(KvSource::Tensors(_)) => 2,
        };
        if nodes.len() != append_nodes + reads.len()
            || inputs.len()
                != past.len() + step.map_or(0, |s| s.len()) + query_ports.len() + mask_ports.len()
        {
            return None;
        }
        let step = match step {
            Some([k, v])
                if k != v
                    && [k, v]
                        .iter()
                        .all(|id| inputs.contains(id) && !past.contains(id)) =>
            {
                Some([name(*k)?, name(*v)?])
            }
            Some(_) => return None,
            None => None,
        };
        let past = match source {
            KvSource::Tensors([k, v]) => History::Tensors([name(k)?, name(v)?]),
            KvSource::Native(id) => History::Native(id),
        };
        Some(Self {
            nodes,
            fields,
            dynamic,
            plan,
            past,
            step,
            queries,
            query_inputs: query_ports.len(),
            mask_inputs: mask_ports.len(),
            heads: heads?,
        })
    }

    /// Incoming fields to borrow in addition to public tensor inputs.
    pub fn fields(&self) -> &[KvRowField] {
        &self.fields
    }

    /// A larger batch or more than one step may require a tensor projection.
    pub fn dynamic_rows(&self) -> bool {
        self.dynamic
    }

    /// A read-only region has no new K/V operands and no successor.
    pub fn appends(&self) -> bool {
        self.step.is_some()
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

    fn row_shapes(
        &self,
        kv_heads: usize,
        key_width: usize,
        value_width: usize,
    ) -> ([[usize; 4]; 2], [usize; 4]) {
        let step = [key_width, value_width].map(|width| [1, kv_heads, 1, width]);
        (step, [1, self.heads, 1, key_width])
    }

    /// Verify full axes before flattening an internal tensor. Equal element
    /// counts cannot distinguish a transposed head and feature dimension.
    pub fn operand_shape(&self, name: &str, history: KvHistory) -> Option<[usize; 4]> {
        let (step, query) = self.row_shapes(history.heads, history.key_width, history.value_width);
        if let Some(i) = self.step.iter().flatten().position(|n| n == name) {
            Some(step[i])
        } else {
            self.queries
                .iter()
                .any(|reader| reader.query == name)
                .then_some(query)
        }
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
        let (step, query) = self.row_shapes(kv_heads, key_width, value_width);
        let context_len = self
            .heads
            .checked_mul(value_width)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(|| {
                error("FP32 context row exceeds addressable size, reduce head count or value width")
            })?;
        let writes = self.step.as_ref().map_or(0, |s| s.len());
        if inputs.rows.len() != writes + self.query_inputs || inputs.masks.len() != self.mask_inputs
        {
            return Err(error(format!(
                "supply {writes} append rows, {} queries and {} Boolean masks, received {} FP32 and {} Bool inputs",
                self.query_inputs,
                self.mask_inputs,
                inputs.rows.len(),
                inputs.masks.len()
            )));
        }
        let read_len = prefix
            .checked_add(usize::from(self.appends()))
            .ok_or_else(|| error("KV row length overflow, reduce prefix"))?;
        let mask_shape = [1, 1, 1, read_len];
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
        let tensor = |name: &str| {
            if let Some(mask) = visibility(name) {
                return Some(Binding {
                    dtype: DataType::Bool,
                    shape: &mask_shape,
                    data: Some(mask),
                });
            }
            let shape = if let Some(i) = match &self.past {
                History::Tensors(names) => names.iter().position(|n| n == name),
                History::Native(_) => None,
            } {
                &past[i]
            } else {
                let shape = if let Some(i) = self.step.iter().flatten().position(|n| n == name) {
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
        };
        self.plan.check(
            tensor,
            |id| {
                matches!(self.past,History::Native(port) if port==id).then_some(KvHistory {
                    batch: 1,
                    heads: kv_heads,
                    length: prefix,
                    key_width,
                    value_width,
                })
            },
            |root, index| {
                let field = self
                    .fields
                    .iter()
                    .find(|f| f.root == root && f.index == index)?;
                tensor(&field.name)
            },
            plan::Boundary::Rows,
            HashMap::new(),
            |_, _| {},
        )?;
        let row =
            |name: &String| get(name).ok_or_else(|| error(format!("missing FP32 row {name:?}")));
        Ok(BoundKvRows {
            region: self,
            key_width,
            value_width,
            context_len,
            kv_heads,
            read_len,
            step: match &self.step {
                Some([k, v]) => Some([row(k)?, row(v)?]),
                None => None,
            },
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
    kv_heads: usize,
    key_width: usize,
    value_width: usize,
    context_len: usize,
    read_len: usize,
    step: Option<[&'a [f32]; 2]>,
    queries: Vec<KvQueryRow<'a>>,
}
impl<'a> BoundKvRows<'a> {
    pub fn region(&self) -> &'a KvRowRegion {
        self.region
    }
    pub fn prefix(&self) -> usize {
        self.read_len - usize::from(self.step.is_some())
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
    /// Physical row count of the observed version, before masking.
    pub fn read_len(&self) -> usize {
        self.read_len
    }
    /// The single checked K/V pair for an append, absent on a borrow.
    pub fn step(&self) -> Option<[&'a [f32]; 2]> {
        self.step
    }
    pub fn queries(&self) -> &[KvQueryRow<'a>] {
        &self.queries
    }
}
