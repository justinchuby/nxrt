//! Optional CPU execution of a closed single-step KV graph. It is safe to
//! substitute the existing causal GQA kernel only at the final query position.
use super::paged_gqa::{PagedGqaConfig, paged_gqa_decode_step, read_paged_gqa};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{
    DataType, Graph, ValueId,
    state::{self, Binding, KvFeedback, KvOp, KvPlan},
};
use nxrt_kv::{KvCacheOps, KvDType, LayerKvDType, PagedKvCache, SequenceId};

/// A proven whole region. Inputs are named contiguous FP32 rows, with the
/// declared past pair supplied by one page sequence. Only the caller knows
/// which model and request own that sequence.
pub struct PagedKvStep {
    plan: KvPlan,
    past: [String; 2],
    step: [String; 2],
    queries: Vec<String>,
    heads: usize,
}

impl PagedKvStep {
    /// Probe a standard graph with caller-declared feedback, or an explicit
    /// graph with its own declarations. A valid but unsupported region returns
    /// None before any page is accessed. Invalid explicit graphs are errors.
    pub fn probe(g: &Graph, feedback: Option<KvFeedback>) -> Result<Option<Self>> {
        let plan = if g.opset_import(state::DOMAIN).is_some() {
            ensure!(
                feedback.is_none(),
                "explicit KV graph already declares its history"
            );
            state::inspect_kv(g).map_err(anyhow::Error::msg)?
        } else {
            let Some(plan) = feedback.and_then(|f| state::recognize_kv(g, &[f])) else {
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
        // Dynamic dimensions are checked again against the concrete page
        // layout at bind time. Decline already incompatible static geometry.
        let mut width = None;
        for &input in g.inputs() {
            let dims = g.value(input).tensor_shape()?;
            if dims.len() != 4
                || dims[0].as_static().is_some_and(|n| n != 1)
                || (!past.contains(&input) && dims[2].as_static().is_some_and(|n| n != 1))
            {
                return None;
            }
            if let Some(d) = dims[3].as_static()
                && *width.get_or_insert(d) != d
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
            let h = g.value(query).tensor_shape()?[1].as_static()?;
            if *heads.get_or_insert(h) != h {
                return None;
            }
            queries.push(name(query)?);
        }
        // No other computation, captures, extra inputs or observable results.
        let append_nodes = if g.opset_import(state::DOMAIN).is_some() {
            3
        } else if g.value(next[0]).producer() == g.value(next[1]).producer() {
            0
        } else {
            2
        };
        if g.num_nodes() != append_nodes + reads.len() || g.inputs().len() != 4 + queries.len() {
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
            plan,
            past,
            step,
            queries,
            heads: heads?,
        })
    }

    /// Stage one append to a private fork. Context rows follow graph output
    /// order. The last two logical outputs stay paged until explicitly fetched.
    pub fn stage<'a>(
        &self,
        cache: &'a mut PagedKvCache,
        parent: SequenceId,
        inputs: &[(&str, &[f32])],
    ) -> Result<StagedKvStep<'a>> {
        let table = &cache.page_table;
        let [layer] = table.layer_configs.as_slice() else {
            anyhow::bail!("paged KV step requires exactly one layer")
        };
        let (h, d) = (layer.num_kv_heads, layer.head_dim);
        ensure!(
            h > 0
                && d > 0
                && table.page_size > 0
                && table.quant_config.as_ref().and_then(|q| q.layer(0))
                    == Some(LayerKvDType {
                        key: KvDType::F32,
                        value: KvDType::F32
                    }),
            "paged KV step requires positive dimensions and FP32 key and value storage"
        );
        let p = cache.len(parent)?;
        let past = [1, h, p, d];
        let step = [1, h, 1, d];
        let query = [1, self.heads, 1, d];
        ensure!(
            inputs.len() == 2 + self.queries.len(),
            "supply exactly the declared KV step and query rows"
        );
        let get = |name: &str| {
            inputs
                .iter()
                .find_map(|&(n, data)| (n == name).then_some(data))
        };
        self.plan
            .bind(|name| {
                let shape = if self.past.iter().any(|n| n == name) {
                    &past
                } else {
                    let shape = if self.step.iter().any(|n| n == name) {
                        &step
                    } else {
                        &query
                    };
                    if get(name)?.len() != shape[1].checked_mul(d)? {
                        return None;
                    }
                    shape
                };
                Some(Binding {
                    dtype: DataType::Float32,
                    shape,
                    mask: None,
                })
            })
            .map_err(anyhow::Error::msg)?;
        let cfg = PagedGqaConfig {
            num_heads: self.heads,
            num_kv_heads: h,
            head_dim: d,
            scale: 1. / (d as f32).sqrt(),
            local_window: 0,
            softcap: None,
        };
        let row = |name: &str| get(name).with_context(|| format!("missing FP32 row {name:?}"));
        let child = cache.fork(parent, p)?;
        let mut staged = StagedKvStep {
            cache,
            child: Some(child),
            contexts: Vec::with_capacity(self.queries.len()),
        };
        let mut scratch = Vec::new();
        for (i, name) in self.queries.iter().enumerate() {
            let q = row(name)?;
            let mut out = vec![0.; q.len()];
            if i == 0 {
                paged_gqa_decode_step(
                    staged.cache,
                    child,
                    &cfg,
                    q,
                    row(&self.step[0])?,
                    row(&self.step[1])?,
                    1,
                    p,
                    &mut out,
                )?;
            } else {
                scratch.resize(d, 0.);
                read_paged_gqa(
                    staged.cache,
                    child,
                    &cfg,
                    q,
                    1,
                    p,
                    0,
                    &mut out,
                    &mut scratch,
                )?;
            }
            staged.contexts.push(out);
        }
        Ok(staged)
    }
}

/// Dropping a candidate releases the fork, including on a failed read. The
/// synchronous CPU step holds exclusive access to its cache until resolved.
#[must_use]
pub struct StagedKvStep<'a> {
    cache: &'a mut PagedKvCache,
    child: Option<SequenceId>,
    contexts: Vec<Vec<f32>>,
}
impl StagedKvStep<'_> {
    pub fn contexts(&self) -> &[Vec<f32>] {
        &self.contexts
    }
    /// Transfer ownership of the successor to the caller. The caller
    /// explicitly retires the parent when all consumers have finished.
    pub fn commit(mut self) -> SequenceId {
        self.child.take().expect("private live candidate")
    }
}

impl Drop for StagedKvStep<'_> {
    fn drop(&mut self) {
        if let Some(child) = self.child.take() {
            let _ = self.cache.remove(child);
        }
    }
}
