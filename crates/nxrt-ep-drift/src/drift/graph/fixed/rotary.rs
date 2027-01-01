//! Split-half rotation reads [1,rows,rotary] or [1,rows,1,rotary] coefficient tables. A scale
//! requests last-axis normalization of all channels before the prefix rotates.
use super::*;
use crate::drift::rotary_layout::{FusedRms, MAX_RMS_WIDTH, RotaryLayout};
use std::collections::HashSet;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Rotary,crate::drift::DRIFT_DOMAIN,"RotaryLayout",1,
 inputs [input,cos,sin], optional [scale],outputs [output],optional [],
 attributes [epsilon:f32="epsilon"=>0.]);
nxrt_ir::define_operator!(pub(in crate::drift::graph) Paired,crate::drift::DRIFT_DOMAIN,"RotaryRmsPair",1,
 inputs [input_a,scale_a,input_b,scale_b,cos,sin],optional [],outputs [output_a,output_b],optional [],
 attributes [epsilon_a:f32="epsilon_a"=>return None,epsilon_b:f32="epsilon_b"=>return None]);

impl Rotary {
    pub(in crate::drift::graph) fn call(self) -> Node {
        let n = self.into_node();
        if self.scale.is_none() {
            n.with_inputs(vec![Some(self.input), Some(self.cos), Some(self.sin)])
        } else {
            n
        }
    }
    pub(in crate::drift::graph) fn layout(self, g: &Graph) -> Option<RotaryLayout> {
        let Self {
            input,
            cos,
            sin,
            scale,
            output,
            epsilon,
        } = self;
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for v in [input, cos, sin, output].into_iter().chain(scale) {
            if g.try_value(v)?.dtype() != DataType::Float32 {
                return None;
            }
            layout.select(v, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            tensor(g, v).ok()?;
        }
        let y = logical_shape(g, output).ok()?;
        let x = logical_shape(g, input).ok()?;
        let [1, rows, heads, width] = *y.as_slice() else {
            return None;
        };
        let table_width = |v| match *logical_shape(g, v).ok()?.as_slice() {
            [1, r, d] | [1, r, 1, d] if r == rows => Some(d),
            _ => None,
        };
        let rotary = table_width(cos)?;
        if table_width(sin)? != rotary
            || rows == 0
            || heads == 0
            || rotary == 0
            || rotary > width
            || rotary % 8 != 0
            || width % 4 != 0
            || nxrt_ir::checked_numel(&y)? > i32::MAX as usize
        {
            return None;
        }
        let rms = if let Some(scale) = scale {
            let dims = logical_shape(g, scale).ok()?;
            if rows != 1
                || width > MAX_RMS_WIDTH as usize
                || !epsilon.is_finite()
                || epsilon < 0.
                || nxrt_ir::checked_numel(&x)? != heads * width
                || dims.last() != Some(&width)
                || nxrt_ir::checked_numel(&dims)? != width
            {
                return None;
            }
            Some(FusedRms { scale, epsilon })
        } else {
            if x != y || epsilon != 0. {
                return None;
            }
            None
        };
        Some(RotaryLayout {
            input,
            cos,
            sin,
            output,
            rms,
            rotary,
        })
    }
}
impl Paired {
    fn join(a: Rotary, b: Rotary) -> Option<Self> {
        if a.cos != b.cos
            || a.sin != b.sin
            || a.output == b.output
            || [b.input, b.scale?].contains(&a.output)
        {
            return None;
        }
        Some(Self {
            input_a: a.input,
            scale_a: a.scale?,
            input_b: b.input,
            scale_b: b.scale?,
            cos: a.cos,
            sin: a.sin,
            output_a: a.output,
            output_b: b.output,
            epsilon_a: a.epsilon,
            epsilon_b: b.epsilon,
        })
    }
    pub(in crate::drift::graph) fn layouts(
        self,
        g: &Graph,
    ) -> Option<(RotaryLayout, RotaryLayout)> {
        let one = |input, scale, output, epsilon| {
            Rotary {
                input,
                scale: Some(scale),
                output,
                epsilon,
                cos: self.cos,
                sin: self.sin,
            }
            .layout(g)
        };
        let a = one(self.input_a, self.scale_a, self.output_a, self.epsilon_a)?;
        let b = one(self.input_b, self.scale_b, self.output_b, self.epsilon_b)?;
        (tensor(g, a.output).ok()?.shape()[3] == tensor(g, b.output).ok()?.shape()[3])
            .then_some((a, b))
    }
}
pub(super) struct Single;
impl nxrt_ep_api::registry::KernelSpec for Single {
    type Op<'g> = Rotary;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Rotary, g: &Graph) -> bool {
        op.layout(g).is_some()
    }
}
pub(super) struct Joint;
impl nxrt_ep_api::registry::KernelSpec for Joint {
    type Op<'g> = Paired;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Paired, g: &Graph) -> bool {
        op.layouts(g).is_some()
    }
}

pub(in crate::drift::graph) fn discover(
    g: &Graph,
    matcher: &MatchSession<'_>,
    allow_rms: bool,
    selection: &mut selection::Selection<'_>,
    skipped: &mut HashSet<NodeId>,
    enabled: impl Fn(Rotary) -> bool,
) -> HashMap<NodeId, Rotary> {
    let mut calls = HashMap::new();
    for node in g
        .nodes()
        .values()
        .filter(|n| matches!(n.op_type.as_str(), "Concat" | "Add"))
    {
        let Some((layout, removed)) =
            crate::drift::rotary_layout::recognize(g, node, matcher, allow_rms)
        else {
            continue;
        };
        let op = Rotary {
            input: layout.input,
            cos: layout.cos,
            sin: layout.sin,
            output: layout.output,
            scale: layout.rms.as_ref().map(|r| r.scale),
            epsilon: layout.rms.map_or(0., |r| r.epsilon),
        };
        if op.layout(g).is_some()
            && selection.commit(
                selection::Candidate::new(node.id(), removed),
                skipped,
                || enabled(op),
            )
        {
            calls.insert(node.id(), op);
        }
    }
    calls
}
pub(in crate::drift::graph) fn combine(
    g: &Graph,
    order: &[NodeId],
    selection: &mut selection::Selection<'_>,
    skipped: &mut HashSet<NodeId>,
    calls: &mut HashMap<NodeId, Rotary>,
    enabled: impl Fn(Paired) -> bool,
) -> HashMap<NodeId, Paired> {
    let mut pairs = HashMap::new();
    let mut pending = HashMap::new();
    for &b in order {
        let Some(&op) = calls.get(&b) else {
            continue;
        };
        if op.scale.is_none() {
            continue;
        }
        let Ok(output) = tensor(g, op.output) else {
            continue;
        };
        let key = (op.cos, op.sin, output.shape()[3]);
        let Some(a) = pending.remove(&key) else {
            pending.insert(key, b);
            continue;
        };
        let first = calls[&a];
        let Some(pair) = Paired::join(first, op) else {
            continue;
        };
        let positions = selection.schedule();
        if g.consumers(first.output)
            .iter()
            .any(|id| positions.get(id).is_some_and(|&p| p < positions[&b]))
        {
            continue;
        }
        if selection.upgrade(
            selection::Candidate::new(b, [a]).publish([first.output]),
            skipped,
            || enabled(pair),
        ) {
            calls.remove(&a);
            calls.remove(&b);
            pairs.insert(b, pair);
        }
    }
    pairs
}
pub(crate) struct FuseRotary;
impl OptimizationPass for FuseRotary {
    fn name(&self) -> &str {
        "DriftRotaryFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g.nodes().values().any(|n| n.op_type == "Slice") || has_symbolic_shapes(g) {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let mut selection = selection::Selection::new(g, &order);
        let mut skipped = HashSet::new();
        let mut calls = discover(
            g,
            &MatchSession::new(g)?,
            true,
            &mut selection,
            &mut skipped,
            |op| {
                g.outputs().contains(&op.output)
                    && g.consumers(op.output).is_empty()
                    && unique_inputs(&op.call())
            },
        );
        if calls.is_empty() {
            return Ok(());
        }
        let pairs = combine(g, &order, &mut selection, &mut skipped, &mut calls, |op| {
            unique_inputs(&op.into_node())
        });
        *g = selection
            .rewrite_specialized::<emission::private::Kind, _>(
                [],
                |_| {
                    order
                        .iter()
                        .filter_map(|id| {
                            let n = calls
                                .get(id)
                                .map(|op| op.call())
                                .or_else(|| pairs.get(id).map(|op| op.into_node()))?;
                            Some((*id, n))
                        })
                        .collect::<Vec<_>>()
                },
                encoded_parameter,
            )?
            .finish()?
            .into_owned();
        Ok(())
    }
}

// Recreate the same rotation from independent primitives when a fused
// dispatch is disabled or the live device cannot normalize a full head.
pub(in crate::drift::graph) fn separate(
    builder: &mut Builder,
    layout: &RotaryLayout,
    input: &Value,
    cos: &Value,
    sin: &Value,
    scale: Option<&Value>,
    output: Tensor,
) -> Result<Value> {
    let [_, rows, heads, width] = output.shape();
    let mut x = builder.reshape(input, output.shape())?;
    if let (Some(rms), Some(scale)) = (&layout.rms, scale) {
        let spec = crate::layer_normalization::Spec::last_axis_fp32_rms(4, rms.epsilon)
            .ok_or_else(|| invalid("RotaryLayout requires a finite nonnegative RMS epsilon"))?;
        let scale = builder.reshape(scale, [1, 1, 1, width])?;
        x = spec.emit_graph_rms(builder, &x, &scale, &[0, 1, 2, 3], false)?;
    }
    let end = layout.rotary as i32;
    let part =
        |b: &mut Builder, start, end| b.slice(&x, [0, 0, 0, start], [1, rows, heads, end], [1; 4]);
    let first = part(builder, 0, end / 2)?;
    let second = part(builder, end / 2, end)?;
    let neg = builder.unary(Unary::Neg, &second)?;
    let swapped = builder.concat(&[neg, first], 3)?;
    let front = part(builder, 0, end)?;
    let c = builder.reshape(cos, [1, rows, 1, end])?;
    let s = builder.reshape(sin, [1, rows, 1, end])?;
    let left = builder.binary(Binary::Mul, &front, &c)?;
    let right = builder.binary(Binary::Mul, &swapped, &s)?;
    let rot = builder.binary(Binary::Add, &left, &right)?;
    if end == width {
        return Ok(rot);
    }
    let tail = part(builder, end, width)?;
    builder.concat(&[rot, tail], 3)
}
