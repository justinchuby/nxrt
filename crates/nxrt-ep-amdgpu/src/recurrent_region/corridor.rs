use std::collections::BTreeSet;

use nxrt_ep_api::{EpError, Result};
use nxrt_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, ValueId, gguf_functions, pattern::MatchSession,
};

use crate::{packed_projection::Geometry, residual_rms, rms_norm};

#[derive(Clone, Debug)]
pub(crate) struct Boundary {
    pub(crate) outer: Vec<NodeId>,
    pub(crate) ffn_width: usize,
    pub(crate) pair_in: [ValueId; 3],
    pub(crate) pair_out: [ValueId; 3],
    ingress: ([ValueId; 2], ValueId),
    residuals: [([ValueId; 3], [ValueId; 2]); 2],
}

fn producer(g: &Graph, v: ValueId) -> Option<&Node> {
    g.value(v).producer().map(|n| g.node(n))
}

fn plain(g: &Graph, n: &Node, op: &str) -> bool {
    n.is_default_domain()
        && g.effective_opset(n) == Some(29)
        && n.op_type == op
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
}

fn owned(g: &Graph, id: ValueId) -> bool {
    g.is_constant_initializer(id) && g.value(id).producer().is_none()
}

fn dense(g: &Graph, v: ValueId, dims: &[Dim]) -> bool {
    let value = g.value(v);
    value.dtype() == DataType::Float32 && value.shape() == dims && value.layout.strides.is_none()
}

fn norm(g: &Graph, value: ValueId) -> Option<(&Node, ValueId, ValueId, rms_norm::Spec)> {
    let n = producer(g, value)?;
    let [Some(x), Some(scale)] = n.inputs() else {
        return None;
    };
    if !plain(g, n, "RMSNormalization")
        || n.attr("axis").and_then(Attribute::as_int) != Some(-1)
        || !owned(g, *scale)
    {
        return None;
    }
    let spec = rms_norm::Spec::parse(n, 29).ok()?;
    let [xv, sv] = [*x, *scale].map(|v| g.value(v));
    if !dense(g, value, xv.shape()) || !dense(g, *x, xv.shape()) {
        return None;
    }
    spec.check_inputs(
        &[xv.shape().to_vec(), sv.shape().to_vec()],
        &[xv.dtype(), sv.dtype()],
        &[xv.layout.clone(), sv.layout.clone()],
    )
    .ok()?;
    Some((n, *x, *scale, spec))
}

fn add(g: &Graph, value: ValueId) -> Option<(&Node, ValueId, ValueId)> {
    let n = producer(g, value)?;
    let [Some(a), Some(b)] = n.inputs() else {
        return None;
    };
    let dims = g.value(value).shape();
    (plain(g, n, "Add")
        && n.attributes.is_empty()
        && a != b
        && [value, *a, *b].into_iter().all(|v| dense(g, v, dims)))
    .then_some((n, *a, *b))
}

struct Widths {
    width: usize,
    depth: usize,
}

fn q8(g: &Graph, v: ValueId) -> Option<(&Node, ValueId, ValueId, Widths)> {
    let n = producer(g, v)?;
    let gguf_functions::VerifiedGgufOp::PackedMulMat(spec) = gguf_functions::parse_verified(n)?
    else {
        return None;
    };
    if spec.format != nxrt_ir::dequantize_packed::Format::Q8_0 {
        return None;
    }
    Geometry::from_spec(n, g.effective_opset(n)?, gguf_functions::parse_verified(n)).ok()?;
    let geo = Widths {
        width: usize::try_from(spec.width).ok()?,
        depth: usize::try_from(spec.depth).ok()?,
    };
    let [Some(x), Some(w)] = n.inputs() else {
        return None;
    };
    let packed = g.value(*w);
    let bytes = geo
        .width
        .checked_mul(geo.depth.checked_div(32)?)?
        .checked_mul(34)?;
    (geo.depth.is_multiple_of(32)
        && owned(g, *w)
        && packed.dtype() == DataType::Uint8
        && packed.shape() == [Dim::Static(bytes)]
        && packed.layout.strides.is_none()
        && n.attributes.is_empty()
        && !n.has_runtime_artifact())
    .then_some((n, *x, *w, geo))
}

pub(crate) fn prove(g: &Graph) -> Option<Boundary> {
    let [next, skip, history, matrix] = *g.outputs() else {
        return None;
    };
    let [x, h, s] = *g.inputs() else { return None };
    if !g.subgraphs().is_empty() {
        return None;
    }
    let [Dim::Static(1), rows @ Dim::Symbolic(_), Dim::Static(hidden)] = *g.value(x).shape() else {
        return None;
    };
    let (end, actual_skip, end_scale, _) = norm(g, next)?;
    let (add2, mid, down) = add(g, skip)?;
    if skip != actual_skip {
        return None;
    }
    let (dn, gated, dw, dg) = q8(g, down)?;
    let act = producer(g, gated)?;
    let [Some(gate), Some(up)] = act.inputs() else {
        return None;
    };
    if !plain(g, act, "SwiGLU") || !nxrt_ir::standard_math::is_unit_swiglu(g, act) {
        return None;
    }
    let (gn, post, gw, gg) = q8(g, *gate)?;
    let (un, up_source, uw, ug) = q8(g, *up)?;
    if post != up_source
        || gg.depth != hidden
        || ug.depth != hidden
        || gg.width != ug.width
        || dg.depth != gg.width
        || dg.width != hidden
        || ![*gate, *up, gated]
            .into_iter()
            .all(|v| dense(g, v, &[1.into(), rows, gg.width.into()]))
    {
        return None;
    }
    let (post_n, actual_mid, post_scale, _) = norm(g, post)?;
    let (add1, public, projected) = add(g, mid)?;
    if actual_mid != mid || public != x {
        return None;
    }
    let (out, _, _, _) = q8(g, projected)?;
    // Both observed outputs, plus the same original activation feeding the
    // two source projections, must survive the exact inner paired proof.
    let normalization = g
        .uses(x)
        .into_iter()
        .filter_map(|(id, slot)| {
            let n = g.node(id);
            (slot == 0 && plain(g, n, "RMSNormalization")).then(|| n.outputs()[0].unwrap())
        })
        .collect::<Vec<_>>();
    let [pre] = *normalization.as_slice() else {
        return None;
    };
    let (entry, actual_x, entry_scale, _) = norm(g, pre)?;
    if actual_x != x
        || ![next, skip, projected, mid, down, pre, post]
            .into_iter()
            .all(|v| dense(g, v, &[1.into(), rows, hidden.into()]))
    {
        return None;
    }
    let outer = [entry, add1, post_n, gn, un, act, dn, add2, end]
        .map(Node::id)
        .to_vec();
    let packed = g
        .nodes()
        .values()
        .filter(|n| {
            matches!(
                gguf_functions::parse_verified(n),
                Some(gguf_functions::VerifiedGgufOp::PackedMulMat(_))
            )
        })
        .collect::<Vec<_>>();
    if packed.len() != 6
        || !packed.iter().any(|n| n.id() == out.id())
        || packed
            .iter()
            .map(|n| n.inputs()[1])
            .collect::<BTreeSet<_>>()
            .len()
            != 6
        || [gw, uw, dw].into_iter().any(|id| !owned(g, id))
    {
        return None;
    }
    Some(Boundary {
        outer,
        ffn_width: gg.width,
        pair_in: [pre, h, s],
        pair_out: [projected, history, matrix],
        ingress: ([x, entry_scale], pre),
        residuals: [
            ([x, projected, post_scale], [mid, post]),
            ([mid, down, end_scale], [skip, next]),
        ],
    })
}

impl Boundary {
    pub(crate) fn accepts(
        &self,
        g: &Graph,
        session: &MatchSession<'_>,
        members: &[NodeId],
        inputs: [ValueId; 3],
        outputs: [ValueId; 3],
    ) -> bool {
        let mut all = self.outer.clone();
        all.extend(members);
        let unique = all.iter().copied().collect::<BTreeSet<_>>();
        inputs == self.pair_in
            && outputs == self.pair_out
            && unique.len() == all.len()
            && all.len() == g.num_nodes()
            && session.first_escaping_use(&all, g.outputs()).is_none()
    }

    pub(crate) fn ingress_spec(&self, g: &Graph, n: &Node) -> Result<Option<rms_norm::Spec>> {
        let (inputs, y) = self.ingress;
        if n.outputs() != [Some(y)] {
            return Ok(None);
        }
        let Some((_, x, scale, spec)) = norm(g, y).filter(|(proof, _, _, _)| proof.id() == n.id())
        else {
            return Err(invalid(
                "revalidate final-axis FP32 public ingress and immutable scale",
            ));
        };
        if [x, scale] != inputs || g.inputs().first() != Some(&x) {
            return Err(invalid("bind the original public activation"));
        }
        Ok(Some(spec))
    }

    pub(crate) fn residual_spec(
        &self,
        g: &Graph,
        n: &Node,
        opset: u64,
    ) -> Result<Option<(rms_norm::Spec, usize)>> {
        let Some(&(inputs, _)) = self
            .residuals
            .iter()
            .find(|(_, ys)| n.outputs() == ys.map(Some))
        else {
            return Ok(None);
        };
        if n.inputs() != inputs.map(Some) || !owned(g, inputs[2]) {
            return Err(invalid(
                "bind the certified ordered two-activation residual and its immutable RMS scale",
            ));
        }
        let spec = residual_rms::check_node(g, n, opset)?;
        let width = g
            .value(inputs[0])
            .shape()
            .last()
            .and_then(|d| d.as_static())
            .ok_or_else(|| invalid("bind a statically priced FP32 residual width"))?;
        Ok(Some((spec, width)))
    }
}

fn invalid(detail: &str) -> EpError {
    EpError::KernelFailed(format!("AMD closed Q8 corridor: {detail}"))
}
