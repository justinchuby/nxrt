//! Group the last dimension into equal streams and normalize each stream.
//! Shapes and epsilon suffice to replay. Neither the Reshape producers nor
//! their shape literals are required after selection.
use super::*;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Flat,crate::drift::DRIFT_DOMAIN,"FlatStreamRMS",1,
 inputs [input,scale], optional [], outputs [output], optional [],
 attributes [streams:i64="streams"=>0,epsilon:f32="epsilon"=>1e-5]);

nxrt_ir::define_operator!(pub(in crate::drift::graph) Residual,crate::drift::DRIFT_DOMAIN,"ResidualAddRMS",1,
 inputs [a,b,other,scale], optional [], outputs [output], optional [sum],
 attributes [streams:i64="streams"=>0,epsilon:f32="epsilon"=>1e-5,other_first:i64="other_first"=>0]);

pub(in crate::drift::graph) struct Geometry {
    pub tokens: i32,
    pub streams: i32,
    pub width: i32,
    pub norm: crate::layer_normalization::Spec,
}
impl Geometry {
    // One FP32 partial for each of the four 32-lane subgroups.
    pub(in crate::drift::graph) fn supports_group(info: &ffi::NxrtDriftDeviceInfo) -> bool {
        crate::drift::builder::supports_x(info, 128) && info.max_workgroup_bytes >= 16
    }
}

impl Flat {
    pub(in crate::drift::graph) fn from_match(g: &Graph, m: &FlatStreamRms) -> Option<Self> {
        // A shared expansion stays in the graph. Use its actual output at the
        // boundary instead of secretly reading the original flat input.
        let input = if m.private_input_view.is_some() {
            m.input
        } else {
            g.node(m.norm).inputs()[0]?
        };
        let op = Self {
            input,
            scale: m.scale,
            output: m.output,
            streams: m.streams.into(),
            epsilon: m.epsilon,
        };
        op.geometry(g)?;
        Some(op)
    }
    pub(in crate::drift::graph) fn geometry(&self, g: &Graph) -> Option<Geometry> {
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for v in [self.input, self.scale, self.output] {
            if g.try_value(v)?.dtype() != DataType::Float32 {
                return None;
            }
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
        }
        let [1, 1, tokens, total] = tensor(g, self.output).ok()?.shape() else {
            return None;
        };
        let streams = i32::try_from(self.streams).ok()?;
        if tokens < 1 || streams < 2 || total % streams != 0 {
            return None;
        }
        let width = total / streams;
        if !(4..=2048).contains(&width) || width % 4 != 0 {
            return None;
        }
        let x = tensor(g, self.input).ok()?.shape();
        let scale = tensor(g, self.scale).ok()?.shape();
        if (x != [1, 1, tokens, total] && x != [1, tokens, streams, width])
            || (scale != [1, 1, streams, width] && scale != [1, 1, 1, total])
        {
            return None;
        }
        Some(Geometry {
            tokens,
            streams,
            width,
            norm: crate::layer_normalization::Spec::last_axis_fp32_rms(4, self.epsilon)?,
        })
    }
}
impl Residual {
    pub(in crate::drift::graph) fn from_match(
        m: &crate::drift::prologue_fusion::FusedResidualAddRms,
    ) -> Self {
        Self {
            a: m.inner_a,
            b: m.inner_b,
            other: m.outer_other,
            scale: m.scale,
            output: m.norm_out,
            sum: Some(m.sum_out),
            streams: m.streams.into(),
            epsilon: m.eps,
            other_first: m.outer_other_first.into(),
        }
    }
    pub(in crate::drift::graph) fn geometry(&self, g: &Graph) -> Option<Geometry> {
        let geo = Flat {
            input: self.a,
            scale: self.scale,
            output: self.output,
            streams: self.streams,
            epsilon: self.epsilon,
        }
        .geometry(g)?;
        if geo.tokens != 1
            || geo.streams != 4
            || !matches!(self.other_first, 0 | 1)
            || self.sum == Some(self.output)
        {
            return None;
        }
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for v in [self.a, self.b, self.other].into_iter().chain(self.sum) {
            if g.try_value(v)?.dtype() != DataType::Float32
                || tensor(g, v).ok()?.shape() != [1, 1, 1, geo.streams * geo.width]
            {
                return None;
            }
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
        }
        Some(geo)
    }
}
pub(super) struct Normalize;
impl nxrt_ep_api::registry::KernelSpec for Normalize {
    type Op<'g> = Flat;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Flat, g: &Graph) -> bool {
        op.geometry(g).is_some()
    }
}
pub(super) struct AddNormalize;
impl nxrt_ep_api::registry::KernelSpec for AddNormalize {
    type Op<'g> = Residual;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Residual, g: &Graph) -> bool {
        op.geometry(g).is_some()
    }
}

impl Residual {
    pub(in crate::drift::graph) fn call(mut self, expose: bool) -> Node {
        if !expose {
            self.sum = None;
        }
        let mut n = self.into_node();
        if self.sum.is_none() {
            n.pop_output();
        }
        n
    }
}

/// Claim boundary patterns before generic regions split up the views.
/// Leave internal streams available to the larger writeback and n-gram
/// programs, which are chosen by whole-graph discovery.
pub(crate) struct FuseStreamRms;
impl OptimizationPass for FuseStreamRms {
    fn name(&self) -> &str {
        "DriftStreamRmsFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g
            .nodes()
            .values()
            .any(|n| n.is_default_domain() && n.op_type == "RMSNormalization")
        {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let matcher = MatchSession::new(g)?;
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = std::collections::HashSet::new();
        let mut calls = Vec::new();
        let mut flats = HashMap::new();
        for &id in &order {
            let n = g.node(id);
            if n.op_type != "Reshape" {
                continue;
            }
            let Some(m) = match_flat_stream_rms(g, &matcher, n) else {
                continue;
            };
            if !selection.exposed(m.output) || m.private_input_view.is_none() {
                continue;
            }
            if g.value(m.input).producer().is_some() {
                flats.insert(id, m);
                continue;
            }
            let Some(op) = Flat::from_match(g, &m) else {
                continue;
            };
            let call = op.into_node();
            if unique_inputs(&call)
                && selection.commit(
                    selection::Candidate::new(id, m.private_input_view.into_iter().chain([m.norm])),
                    &mut skipped,
                    || true,
                )
            {
                calls.push((id, call));
            }
        }
        for (id, m) in crate::drift::prologue_fusion::match_residual_add_rms(
            g,
            &matcher,
            &flats,
            &selection.schedule(),
            &skipped,
        ) {
            let flat = &flats[&m.flat_id];
            let op = Residual::from_match(&m);
            let body = m
                .skipped
                .iter()
                .copied()
                .chain(flat.private_input_view)
                .chain([flat.norm]);
            if op.geometry(g).is_some()
                && unique_inputs(&op.into_node())
                && selection.commit(
                    selection::Candidate::new(id, body).publish([m.sum_out, m.norm_out]),
                    &mut skipped,
                    || true,
                )
            {
                calls.push((
                    id,
                    op.call(selection.region(id).outputs.contains(&m.sum_out)),
                ));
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
