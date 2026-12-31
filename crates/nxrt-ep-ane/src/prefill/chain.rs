//! Fuse a private activated packed projection into its FP16 consumer.
//! Only rewrite fully static regions selected in their entirety. A session
//! negotiating individual placements must retain both original offers.
use super::*;
use nxrt_ir::graph_rewrite::{PassContext, Result as PassResult};

use nxrt_ep_api::registry::{KernelSpec, select_typed_node};
use nxrt_ir::operator::Operator;
use nxrt_optimizer::selection::{Candidate, Selection};

const DOMAIN: &str = "pkg.nxrt._private.ane";
const OP: &str = "ActivatedProjectionPair";

// The packed bank carries K, N (hidden width), format and epilogue.
// The final FP16 [output, hidden] initializer fixes the second projection.
// No placement decision or compiled program crosses the wire.
pub(super) struct Pair<'g> {
    node: &'g Node,
    pub(super) shapes: Vec<Vec<usize>>,
    pub(super) region: Region,
}

pub(super) fn matches(n: &Node) -> bool {
    n.domain() == DOMAIN && n.op_type == OP
}

fn types(d: &[DataType]) -> bool {
    use DataType::{Float16, Float32, Uint8};
    matches!(
        d,
        [Float32, Uint8, Float16] | [Float32, Uint8, Float32, Float16]
    )
}

pub(super) fn parse(n: &Node, shapes: &[Vec<usize>]) -> Option<Region> {
    if !matches(n)
        || n.has_runtime_artifact()
        || !n.overload.is_empty()
        || n.version.is_some_and(|v| v != 1)
        || !matches!(n.outputs(), [Some(_)])
        || n.inputs().iter().any(Option::is_none)
        || n.inputs().len() != shapes.len()
    {
        return None;
    }
    let (down, up) = shapes.split_last()?;
    let &[width, hidden] = down.as_slice() else {
        return None;
    };
    let (rows, k, h, format) = packed::matrix_geometry(n, up)?;
    nxrt_quantization::validate_gguf_format(format).ok()?;
    let activation = packed::epilogue(n)??;
    if h != hidden
        || width == 0
        || k.max(hidden).max(width) > MAX_CHANNELS
        || rows <= 1
        || rows > i32::MAX as usize
        || !hidden.is_multiple_of(ane::DataType::Float32.aligned_row_stride(1))
    {
        return None;
    }
    rows.checked_mul(k.max(hidden).max(width))?.checked_mul(4)?;
    hidden
        .checked_mul(k.checked_add(width)?.checked_add(1)?)?
        .checked_mul(4)?;
    Some(Region {
        rows,
        k,
        n: width,
        op: Operation::Activated {
            format,
            activation,
            bias: up.len() == 3,
            hidden: Some(hidden),
        },
    })
}

impl<'g> Operator<'g> for Pair<'g> {
    fn decode(g: &'g Graph, node: &'g Node) -> Option<Self> {
        if !matches(node)
            || g.opset_import(DOMAIN).is_some_and(|v| v != 1)
            || g.effective_opset(node) != Some(1)
        {
            return None;
        }
        let layouts = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        let dims = |id| {
            layouts.select(id, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            nxrt_ir::as_static_shape(g.try_value(id)?.tensor_shape()?)
        };
        let mut d = Vec::new();
        let mut shapes = Vec::new();
        for (slot, id) in node.inputs().iter().enumerate() {
            let id = (*id)?;
            let shape = dims(id)?;
            let dtype = g.value(id).dtype();
            if slot > 0 {
                let w = g.initializer(id)?;
                if !g.is_constant_initializer(id) || w.dims() != shape || w.dtype() != dtype {
                    return None;
                }
            }
            d.push(dtype);
            shapes.push(shape);
        }
        if !types(&d) {
            return None;
        }
        let region = parse(node, &shapes)?;
        let mut expected = shapes[0].clone();
        *expected.last_mut()? = region.n;
        let y = node.outputs()[0]?;
        if dims(y)? != expected
            || g.value(y).dtype() != DataType::Float32
            || node.inputs().contains(&Some(y))
        {
            return None;
        }
        Some(Self {
            node,
            shapes,
            region,
        })
    }
}
struct PairKernel;
impl KernelSpec for PairKernel {
    type Op<'g> = Pair<'g>;
    type Context = Profile;
    fn admits(&self, op: &Pair<'_>, p: &Profile) -> bool {
        p.min_rows.get() > 1 && p.select(op.node, &op.region)
    }
}
pub(super) fn select<'g>(g: &'g Graph, n: &'g Node, p: Profile) -> Option<Pair<'g>> {
    select_typed_node(&[PairKernel], g, n, &p).map(|s| s.op)
}
pub(super) fn supports(
    n: &Node,
    p: Profile,
    s: &[Shape],
    d: &[DataType],
    l: &[TensorLayout],
) -> bool {
    let Some(shapes) = s
        .iter()
        .map(|x| nxrt_ir::as_static_shape(x))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    types(d)
        && d.len() == s.len()
        && l.len() == s.len()
        && l.iter()
            .zip(&shapes)
            .all(|(layout, shape)| layout.is_contiguous(shape))
        && p.min_rows.get() > 1
        && parse(n, &shapes).is_some_and(|r| p.select(n, &r))
}
pub(super) struct Fuse(pub Profile);
impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        "FuseActivatedProjectionPair"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> PassResult<()> {
        if !g.subgraphs().is_empty()
            || g.model_functions
                .values()
                .any(|f| !f.body.required_outer_names().is_empty())
        {
            return Ok(());
        }
        if g.opset_import(DOMAIN).is_some_and(|v| v != 1) {
            return Ok(());
        }
        let order = g.topological_order().map_err(|e| vec![e])?;
        let mut selection = Selection::new(g, &order);
        let mut skipped = std::collections::HashSet::new();
        let mut pending = Vec::new();
        for id in order {
            let down = g.node(id);
            if down.op_type != HALF_OP || !self.0.candidate(g, down) || down.has_runtime_artifact()
            {
                continue;
            }
            let Some((up, mid, fused)) = self.collapse(g, down) else {
                continue;
            };
            if selection.commit(Candidate::new(id, [up]), &mut skipped, || {
                select(g, &fused, self.0).is_some()
            }) {
                pending.push((id, up, mid, fused));
            }
        }
        for (id, up, mid, fused) in pending {
            g.ensure_opset_import(DOMAIN, 1);
            g.set_node_outputs(id, vec![]);
            g.remove_node(id);
            g.replace_node(up, fused);
            g.gc_value_if_orphan(mid);
        }
        g.validate()?;
        Ok(())
    }
}
impl Fuse {
    fn collapse(
        &self,
        g: &Graph,
        down: &Node,
    ) -> Option<(nxrt_ir::NodeId, nxrt_ir::ValueId, Node)> {
        let [Some(mid), Some(w)] = down.inputs() else {
            return None;
        };
        nxrt_optimizer::selection::private_use(g, *mid)?;
        let up = g.node(g.value(*mid).producer()?);
        if !packed::prefill_candidate(g, up) || up.has_runtime_artifact() {
            return None;
        }
        let dims = |id| nxrt_ir::as_static_shape(g.value(id).tensor_shape()?);
        let shapes = up
            .inputs()
            .iter()
            .map(|x| dims((*x)?))
            .collect::<Option<Vec<_>>>()?;
        let first = Region::parse(up, &shapes)?;
        if !matches!(first.op, Operation::Activated { .. }) {
            return None;
        }
        let mut expected = shapes[0].clone();
        *expected.last_mut()? = first.n;
        if dims(*mid)? != expected {
            return None;
        }
        let weight = dims(*w)?;
        let second = Region::parse(down, &[expected.clone(), weight.clone()])?;
        *expected.last_mut()? = second.n;
        if dims(down.outputs()[0]?)? != expected {
            return None;
        }
        if !self.0.select(up, &first) || !self.0.select(down, &second) {
            return None;
        }
        let mut fused = up.clone();
        fused.set_domain(DOMAIN);
        fused.version = Some(1);
        fused.op_type = OP.into();
        fused.extend_inputs([Some(*w)]);
        fused.set_outputs(down.outputs().to_vec());
        Some((up.id(), *mid, fused))
    }
}
