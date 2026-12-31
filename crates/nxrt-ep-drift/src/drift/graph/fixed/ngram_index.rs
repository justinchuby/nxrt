//! One decode step of token history and per-order embedding indices.
//! Table lengths determine the context and number of heads per order.
//! The same checked descriptor drives Metal and compact host row selection.
use super::*;

nxrt_ir::define_operator!(owned pub(in crate::drift) NgramIndex,crate::drift::DRIFT_DOMAIN,"NgramIndex",1,
 inputs [past_tokens,token_ids],optional [],outputs [indices],optional [present_tokens],
 attributes [eos_token:i64="eos_token"=>return None,
 multipliers:Vec<i64>="multipliers"=>return None,
 head_vocab_sizes:Vec<i64>="head_vocab_sizes"=>return None,
 head_offsets:Vec<i64>="head_offsets"=>return None]);

impl NgramIndex {
    pub(in crate::drift) fn geometry(&self, g: &Graph) -> Option<(usize, usize)> {
        let context = self.multipliers.len().checked_sub(1)?;
        let heads = self.head_vocab_sizes.len();
        if !(1..=8).contains(&context)
            || !(2..=64).contains(&heads)
            || !heads.is_multiple_of(2)
            || !heads.is_multiple_of(context)
            || self.head_offsets.len() != heads
            || self.head_vocab_sizes.iter().any(|v| *v <= 0)
            || self.present_tokens == Some(self.indices)
        {
            return None;
        }
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        let check = |v, shape: &[usize]| -> Option<()> {
            if g.try_value(v)?.dtype() != DataType::Int64 || logical_shape(g, v).ok()? != shape {
                return None;
            }
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            tensor(g, v).ok()?;
            Some(())
        };
        check(self.past_tokens, &[1, context])?;
        check(self.token_ids, &[1, 1])?;
        check(self.indices, &[1, 1, heads])?;
        if let Some(v) = self.present_tokens {
            check(v, &[1, context])?;
        }
        Some((context, heads / context))
    }
    pub(in crate::drift::graph) fn call(
        mut self,
        selection: &selection::Selection<'_>,
        anchor: NodeId,
    ) -> Node {
        let region = selection.region(anchor);
        self.present_tokens = self.present_tokens.filter(|v| region.outputs.contains(v));
        let omit = self.present_tokens.is_none();
        let mut n = self.into_node();
        if omit {
            n.pop_output();
        }
        n
    }
}
pub(super) struct Lookup;
impl nxrt_ep_api::registry::KernelSpec for Lookup {
    type Op<'g> = NgramIndex;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &NgramIndex, g: &Graph) -> bool {
        op.geometry(g).is_some()
    }
}

pub(in crate::drift) fn encoded(n: &Node, slot: usize) -> bool {
    n.is_default_domain()
        && matches!(
            (n.op_type.as_str(), slot),
            ("Slice", 1..=4)
                | ("Reshape" | "Unsqueeze" | "Mod", 1)
                | ("Where", 2)
                | ("Mul" | "Equal" | "Add", 0 | 1)
        )
}

pub(crate) struct FuseIndex;
impl OptimizationPass for FuseIndex {
    fn name(&self) -> &str {
        "DriftNgramIndexFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g
            .nodes()
            .values()
            .any(|n| n.is_default_domain() && n.op_type == "BitwiseXor")
        {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = std::collections::HashSet::new();
        let mut calls = Vec::new();
        for (id, m) in crate::drift::prologue_fusion::match_ngram_hash(
            g,
            &order,
            &selection.schedule(),
            &skipped,
        ) {
            if m.op.past_tokens == m.op.token_ids {
                continue;
            }
            let Some(present) = m.op.present_tokens else {
                continue;
            };
            if selection.commit(
                selection::Candidate::new(id, m.skipped).publish([present, m.op.indices]),
                &mut skipped,
                || true,
            ) {
                calls.push((id, m.op.call(&selection, id)));
            }
        }
        if !calls.is_empty() {
            *g = selection
                .rewrite_specialized::<emission::private::Kind, _>(
                    [],
                    |_| calls.into_iter(),
                    encoded_parameter,
                )?
                .finish()?
                .into_owned();
        }
        Ok(())
    }
}
