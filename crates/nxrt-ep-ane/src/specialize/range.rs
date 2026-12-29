//! Optional FP16 range reduction in closed convolutional residuals.
use super::*;
use nxrt_ir::Attribute;

pub(super) const SCALE: f32 = 1. / 64.;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum GroupNorm {
    #[default]
    Strict,
    Half,
    Scaled,
}
impl GroupNorm {
    pub(crate) fn parse(raw: Option<&str>) -> nxrt_ep_api::Result<Self> {
        match raw {
            None | Some("0") => Ok(Self::Strict),
            Some("1") => Ok(Self::Half),
            Some("scaled") => Ok(Self::Scaled),
            _ => Err(error(
                "set ep.ane.allow_fp16_group_norm to 0 or 1, or use scaled for high-range residuals",
            )),
        }
    }
}

fn unstashed(g: &Graph, n: &Node) -> Option<ValueId> {
    if n.op_type != "GroupNormalization" || !n.is_default_domain() || n.attr("stash_type").is_some()
    {
        return None;
    }
    let x = input(n, 0).ok()?;
    (g.value(x).dtype() == DataType::Float32 || reduced(g.value(x).dtype())).then_some(x)
}
fn implicit(g: &Graph, n: &Node) -> Option<ValueId> {
    unstashed(g, n).filter(|&x| g.value(x).dtype() == DataType::Float32)
}

#[derive(Default)]
pub(super) struct RangePlan {
    policy: GroupNorm,
    pub(super) weights: HashSet<ValueId>,
    scaled: HashSet<ValueId>,
}

impl RangePlan {
    pub(super) fn new(g: &Source, policy: GroupNorm, regions: &HashMap<ValueId, Region>) -> Self {
        let mut plan = Self {
            policy,
            ..Default::default()
        };
        if policy != GroupNorm::Scaled {
            return plan;
        }
        let mut visited = HashSet::new();
        for start in g.nodes().values().filter_map(|n| implicit(g, n)) {
            if visited.contains(&start) {
                continue;
            }
            let Some(values) = closed(g, start, regions, &mut visited) else {
                continue;
            };
            // For y=s*(Wx+b), pack sW and sb at the entrance. If the
            // input already carries s, only the bias needs adjustment.
            for &v in &values {
                if let Ok(n) = producer(g, v, "Conv") {
                    let skip =
                        usize::from(n.input_values().next().is_some_and(|x| values.contains(&x)));
                    plan.weights.extend(n.input_values().skip(1 + skip));
                }
            }
            plan.scaled.extend(values);
        }
        plan
    }

    pub(super) fn projection_scale(&self, out: ValueId) -> f32 {
        if self.scaled.contains(&out) {
            SCALE
        } else {
            1.
        }
    }

    pub(super) fn adjust(&self, g: &Graph, n: &Node) -> Option<Node> {
        if self.policy == GroupNorm::Strict {
            return None;
        }
        let x = unstashed(g, n)?;
        let mut node = n.clone();
        node.attributes
            .insert("stash_type".into(), Attribute::Int(10));
        if self.scaled.contains(&x) {
            let eps = n.attr("epsilon").map_or(Some(1e-5), Attribute::as_float)?;
            // Var(s*x) = s² Var(x). Preserve a positive denominator for
            // constant groups even when s² epsilon rounds to zero.
            let scaled = (eps * SCALE * SCALE).max(f16::from_bits(1).to_f32());
            node.attributes
                .insert("epsilon".into(), Attribute::Float(scaled));
        }
        Some(node)
    }
}

// Follow both directions across additions and adjacent convolutions. Reject
// the entire component if a scaled value can escape or an addend is external.
fn closed(
    g: &Source,
    start: ValueId,
    regions: &HashMap<ValueId, Region>,
    visited: &mut HashSet<ValueId>,
) -> Option<HashSet<ValueId>> {
    let mut pending = vec![start];
    let mut values = HashSet::new();
    while let Some(v) = pending.pop() {
        if !values.insert(v) {
            continue;
        }
        if !visited.insert(v)
            || g.value(v).is_graph_output()
            || g.value(v).dtype() != DataType::Float32
        {
            return None;
        }
        let n = g.node(g.value(v).producer()?);
        if !n.is_default_domain() {
            return None;
        }
        // Projection packing is local to each Gemm invocation, including
        // a fused channel bias. Its inputs retain their original scale.
        match (regions.get(&v), n.op_type.as_str()) {
            (Some(Region::BiasedProjection { .. }), _) | (None, "Gemm") => {}
            (Some(_), _) => return None,
            (None, "Transpose" | "Reshape") => pending.push(input(n, 0).ok()?),
            (None, "Add") => pending.extend(n.input_values()),
            (None, "Conv") => {
                let x = input(n, 0).ok()?;
                if g.value(x).tensor_shape()?.len() != 4 {
                    return None;
                }
                if producer(g, x, "Conv").is_ok() || producer(g, x, "Add").is_ok() {
                    pending.push(x)
                }
                for w in n.input_values().skip(1) {
                    if g.num_uses(w) != 1
                        || g.value(w).is_graph_output()
                        || !(g.is_constant_initializer(w)
                            || projection::widened_weight(g, w).is_some())
                    {
                        return None;
                    }
                }
            }
            _ => return None,
        }
        for (user, slot) in g.uses(v) {
            let m = g.node(user);
            match m.op_type.as_str() {
                "GroupNormalization" if slot == 0 && implicit(g, m) == Some(v) => {
                    let eps = m.attr("epsilon").map_or(Some(1e-5), Attribute::as_float)?;
                    if eps <= 0. || !f16::from_f32(eps).is_finite() {
                        return None;
                    }
                }
                "Conv" | "Transpose" | "Reshape" if slot == 0 => {
                    pending.push(m.output_values().next()?)
                }
                "Add" => pending.push(m.output_values().next()?),
                _ => return None,
            }
        }
    }
    if !values.iter().any(|&v| producer(g, v, "Conv").is_ok()) {
        return None;
    }
    values
        .iter()
        .any(|&v| producer(g, v, "Add").is_ok())
        .then_some(values)
}
