//! The paired call fixes Q8_0 projections, equal Q/K/V heads and equal
//! key/value widths. Rebuild launch geometry from the live graph, never
//! from identifiers or device handles saved during pattern matching.
use super::*;
use crate::recurrent_region::corridor::{self, Boundary, Q8Layout};
use nxrt_ep_api::{
    device_recording::OWNED_I64_SHAPE_OPERAND_LIMIT,
    registry::{KernelSpec, select_typed_node},
};

const FIXED: usize = 12;
// The first thirteen roles define QKV, Z, beta and alpha.
const FILTER_SHAPE: usize = 13;

pub(super) struct Plan {
    pub(super) input_count: usize,
    pub(super) dimensions: [usize; 5],
    pub(super) literals: Vec<OwnedI64Shape>,
    pub(super) projections: [Q8Layout; 3],
    pub(super) writers: [Spec; 2],
    pub(super) conv_shape: usize,
    pub(super) corridor: Option<Boundary>,
}

// Follow the host-owned Slice and Reshape inputs of the two projection
// branches in source order. Do not accept expected bytes from the model.
fn roles(heads: usize, d: usize, taps: usize) -> Option<Vec<Vec<i64>>> {
    let h = static_i64(heads)?;
    let w = static_i64(d)?;
    let v = h.checked_mul(w)?;
    let c = v.checked_mul(3)?;
    let mut result = vec![
        vec![0],
        vec![c],
        vec![-1],
        vec![0, 0, h, w],
        vec![c],
        vec![c.checked_add(v)?],
        vec![-1],
        vec![0],
        vec![h],
        vec![-1],
        vec![h],
        vec![h.checked_mul(2)?],
        vec![-1],
        vec![c, 1, static_i64(taps)?],
    ];
    result.extend(
        writer::roles(heads, heads, d, d)?
            .into_iter()
            .map(|(_, v)| v),
    );
    result.push(vec![0, 0, v]);
    Some(result)
}

pub(super) fn decode_ports(g: &Graph, n: &Node) -> Option<Plan> {
    if !matches(n)
        || !n.overload.is_empty()
        || n.has_runtime_artifact()
        || n.version.is_some_and(|v| v != 1)
        || n.attributes.len() != 3
        || n.inputs().len() > FIXED + OWNED_I64_SHAPE_OPERAND_LIMIT
    {
        return None;
    }
    let mut inputs = nxrt_ir::operator::Ports::new(n.inputs());
    let [
        x,
        history,
        matrix,
        qkvz,
        ba,
        out,
        alpha,
        negative,
        filter,
        qe,
        ke,
        norm,
    ] = inputs.required::<FIXED>()?;
    let mut outputs = nxrt_ir::operator::Ports::new(n.outputs());
    let [y, next_history, next_matrix] = outputs.required()?;
    outputs.finish()?;
    if qkvz == ba
        || qkvz == out
        || ba == out
        || alpha == negative
        || n.inputs()[3..]
            .iter()
            .any(|v| !v.is_some_and(|id| owns(g, id)))
    {
        return None;
    }
    let [Dim::Static(1), seq @ Dim::Symbolic(_), Dim::Static(hidden)] = *g.value(x).shape() else {
        return None;
    };
    let [
        Dim::Static(1),
        Dim::Static(h),
        Dim::Static(d),
        Dim::Static(v),
    ] = *g.value(matrix).shape()
    else {
        return None;
    };
    let [Dim::Static(channels), Dim::Static(taps)] = *g.value(filter).shape() else {
        return None;
    };
    let past = taps.checked_sub(1)?;
    let width = h.checked_mul(d)?;
    if d != v || channels != width.checked_mul(3)? {
        return None;
    }
    let projections = [
        Q8Layout::new(channels.checked_add(width)?, hidden)?,
        Q8Layout::new(h.checked_mul(2)?, hidden)?,
        Q8Layout::new(hidden, width)?,
    ];
    for (id, layout) in [qkvz, ba, out].into_iter().zip(projections) {
        if !layout.accepts(g, id) || !dense(g, id, DataType::Uint8, &[layout.bytes.into()]) {
            return None;
        }
    }
    let row = [1.into(), seq, hidden.into()];
    let state = nxrt_ir::static_shape([1, h, d, d]);
    let hist = nxrt_ir::static_shape([1, channels, past]);
    if ![x, y].iter().all(|&id| dense(g, id, F32, &row))
        || ![matrix, next_matrix]
            .iter()
            .all(|&id| dense(g, id, F32, &state))
        || ![history, next_history]
            .iter()
            .all(|&id| dense(g, id, F32, &hist))
        || ![alpha, negative]
            .iter()
            .all(|&id| dense(g, id, F32, &[h.into()]))
        || ![qe, ke].iter().all(|&id| dense(g, id, F32, &[]))
        || !dense(g, filter, F32, &[channels.into(), taps.into()])
        || !dense(g, norm, F32, &[d.into()])
    {
        return None;
    }
    let scale = n
        .attr("scale")?
        .as_float()
        .filter(|s| s.is_finite() && *s > 0.)?;
    let epsilon = n
        .attr("rms_epsilon")?
        .as_float()
        .filter(|e| e.is_finite() && *e >= 0.)?;
    let literals = writer::decode_roles(n, FIXED, roles(h, d, taps)?.into_iter())?;
    let conv = usize::try_from(*n.attr("shape_inputs")?.as_ints()?.get(FILTER_SHAPE)?).ok()?;
    Some(Plan {
        input_count: n.inputs().len(),
        dimensions: [hidden, channels, h, d, past],
        literals,
        projections,
        writers: [
            Spec::Conv {
                channels,
                taps,
                history: past,
            },
            Spec::Readout {
                key_heads: h,
                value_heads: h,
                d_k: d,
                d_v: d,
                scale,
                rms: Some(rms_norm::Spec::final_axis(epsilon)),
            },
        ],
        conv_shape: conv,
        corridor: None,
    })
}

impl nxrt_ir::operator::Operator<'_> for Plan {
    fn decode(g: &Graph, n: &Node) -> Option<Self> {
        if g.effective_opset(n) != Some(1) || !g.subgraphs().is_empty() {
            return None;
        }
        let mut plan = decode_ports(g, n)?;
        if g.num_nodes() == 1 {
            if !n.inputs()[..3]
                .iter()
                .copied()
                .eq(g.inputs().iter().copied().map(Some))
                || !n
                    .outputs()
                    .iter()
                    .copied()
                    .eq(g.outputs().iter().copied().map(Some))
            {
                return None;
            }
        } else {
            plan.corridor = Some(corridor::restore(g, n)?);
        }
        if g.inputs().iter().any(|&v| g.is_initializer(v)) {
            return None;
        }
        Some(plan)
    }
}

struct RecorderKernel;
impl KernelSpec for RecorderKernel {
    type Op<'g> = Plan;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, call: &Plan, g: &Graph) -> bool {
        call.literals
            .iter()
            .all(|l| matches_ints(g, l.value, &l.expected, true))
    }
}

pub(super) fn checked(g: &Graph, n: &Node, opset: u64) -> Result<Plan> {
    if opset != 1
        || g.opset_import(DOMAIN) != Some(1)
        || !g.try_node(n.id()).is_some_and(|live| std::ptr::eq(live, n))
    {
        return Err(refuse("bind a live revision 1 paired Q8 recurrent call"));
    }
    select_typed_node(&[RecorderKernel],g,n,g).map(|entry|entry.op)
        .ok_or_else(||refuse("bind a closed Q8 route with exact projection bytes, state ports, immutable literals and residual boundaries"))
}
