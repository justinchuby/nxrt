//! Each of four streams gates the same value vector with its own signed
//! square-root dot product. A query scale requests an additional RMS.
//! Without that port the query is already normalized.
use super::*;
use crate::drift::prologue_fusion::match_conditioned_ngram_gate;

nxrt_ir::define_operator!(pub(in crate::drift) Gate,crate::drift::DRIFT_DOMAIN,"ConditionedNgramGate",1,
 inputs [keys_raw,scale_k,query_src,values,scale_c], optional [scale_q],
 outputs [norm_out], optional [raw_out],
 attributes [eps_k:f32="eps_k"=>1e-5,eps_c:f32="eps_c"=>1e-5,eps_q:f32="eps_q"=>0.0,
 divisor:f32="divisor"=>0.0,floor_eps:f32="floor_eps"=>0.0]);

impl Gate {
    pub(in crate::drift::graph) fn supports_group(&self, info: &ffi::NxrtDriftDeviceInfo) -> bool {
        // Key RMS, dot product, output RMS and optionally query RMS.
        StreamGeometry::supports_group(info)
            && info.max_workgroup_bytes >= if self.scale_q.is_some() { 64 } else { 48 }
    }

    pub(in crate::drift::graph) fn call(mut self, raw: bool) -> Node {
        if !raw {
            self.raw_out = None;
        }
        let mut n = self.into_node();
        if self.scale_q.is_none() {
            n.set_inputs(n.inputs()[..5].to_vec());
        }
        if !raw {
            n.pop_output();
        }
        n
    }
    pub(in crate::drift::graph) fn width(&self, g: &Graph) -> Option<i32> {
        if !self.divisor.is_finite()
            || self.divisor == 0.
            || !self.floor_eps.is_finite()
            || self.floor_eps < 0.
            || [self.eps_k, self.eps_q, self.eps_c]
                .into_iter()
                .any(|e| !e.is_finite() || e < 0.)
            || (self.scale_q.is_none() && self.eps_q != 0.)
            || self.raw_out == Some(self.norm_out)
        {
            return None;
        }
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        let shape = |v| {
            if g.try_value(v)?.dtype() != DataType::Float32 {
                return None;
            }
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            Some(tensor(g, v).ok()?.shape())
        };
        let [1, 1, 1, width] = shape(self.values)? else {
            return None;
        };
        if !(4..=2048).contains(&width) || width % 4 != 0 {
            return None;
        }
        let flat = [1, 1, 1, width * 4];
        for v in [self.keys_raw, self.query_src, self.norm_out]
            .into_iter()
            .chain(self.raw_out)
        {
            if shape(v)? != flat {
                return None;
            }
        }
        for v in [self.scale_k, self.scale_c].into_iter().chain(self.scale_q) {
            let actual = shape(v)?;
            if actual != [1, 1, 4, width] && actual != flat {
                return None;
            }
        }
        Some(width)
    }
}

pub(super) struct Kernel;
impl nxrt_ep_api::registry::KernelSpec for Kernel {
    type Op<'g> = Gate;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Gate, g: &Graph) -> bool {
        op.width(g).is_some()
    }
}

/// Group the complete gate before the generic region pass can split it.
/// The direct compiler owns writeback upgrades. Never absorb their query.
pub(crate) struct FuseNgram;
impl OptimizationPass for FuseNgram {
    fn name(&self) -> &str {
        "DriftNgramGateFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g
            .nodes()
            .values()
            .any(|n| n.is_default_domain() && n.op_type == "Sign")
        {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let session = MatchSession::new(g)?;
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = std::collections::HashSet::new();
        let flats: HashMap<_, _> = order
            .iter()
            .filter_map(|&id| {
                let n = g.node(id);
                if n.op_type != "Reshape" {
                    return None;
                }
                let flat = match_flat_stream_rms(g, &session, n)?;
                if flat.private_input_view.is_none()
                    || g.value(flat.input).producer().is_some_and(|p| {
                        dense_call(g, g.node(p), crate::drift::stream_writeback::OP)
                    })
                {
                    return None;
                }
                Some((id, flat))
            })
            .collect();
        let mut calls = Vec::new();
        for (id, m) in
            match_conditioned_ngram_gate(g, &session, &flats, &selection.schedule(), &skipped)
        {
            let op = m.op;
            let Some(raw) = op.raw_out else { continue };
            if op.width(g).is_none() || !unique_inputs(&op.call(true)) {
                continue;
            }
            let body = m
                .skipped
                .iter()
                .copied()
                .chain(m.consumed_flat_norms.iter().flat_map(|k| {
                    let flat = &flats[k];
                    flat.private_input_view.into_iter().chain([flat.norm])
                }));
            if selection.commit(
                selection::Candidate::new(id, body).publish([raw, op.norm_out]),
                &mut skipped,
                || true,
            ) {
                calls.push((id, op.call(selection.region(id).outputs.contains(&raw))));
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
