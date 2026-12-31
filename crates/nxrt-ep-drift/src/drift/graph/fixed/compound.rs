//! Operators inheriting an existing ONNX or packed-bank attribute schema.
//! Only the port contract changes. Decode the attributes with the same
//! validators as the parent operation to keep arithmetic policies aligned.
use super::*;
use nxrt_ep_api::registry::KernelSpec;
use nxrt_ir::{Attribute, operator::Operator};
pub(in crate::drift::graph) fn private(n: &Node, name: &str) -> Node {
    let mut call = n.clone().with_domain(crate::drift::DRIFT_DOMAIN);
    call.version = Some(1);
    call.op_type = name.into();
    call
}
pub(in crate::drift::graph) fn header(g: &Graph, n: &Node) -> bool {
    n.domain() == crate::drift::DRIFT_DOMAIN
        && g.effective_opset(n) == Some(1)
        && matches!(n.version, None | Some(1))
        && n.overload.is_empty()
        && !n.has_runtime_artifact()
}
pub(in crate::drift::graph) struct Sparse {
    pub spec: crate::attention::AttentionSpec,
    pub indices: ValueId,
    pub width: usize,
}
impl Sparse {
    pub(in crate::drift::graph) fn call(n: &Node, indices: ValueId, width: usize) -> Node {
        let mut inputs = n.inputs()[..4].to_vec();
        inputs[3] = Some(indices);
        let mut call = private(n, "SparseAttention").with_inputs(inputs);
        call.attributes
            .insert("key_count".into(), Attribute::Int(width as i64));
        call
    }
}
impl Operator<'_> for Sparse {
    fn decode(g: &Graph, n: &Node) -> Option<Self> {
        if !header(g, n)
            || n.op_type != "SparseAttention"
            || n.inputs().len() != 4
            || n.outputs().len() != 1
        {
            return None;
        }
        let indices = n.inputs()[3]?;
        let [1, rows, count] = *logical_shape(g, indices).ok()?.as_slice() else {
            return None;
        };
        let mut parent = n.clone().with_domain("");
        parent.op_type = "Attention".into();
        parent.version = Some(29);
        let width = usize::try_from(parent.attributes.remove("key_count")?.as_int()?).ok()?;
        if g.value(indices).dtype() != DataType::Int64
            || rows == 0
            || !(1..=crate::drift::visibility::MAX_COMPACT_COUNT).contains(&count)
            || !(1..=1_048_576).contains(&width)
        {
            return None;
        }
        let spec = crate::attention::AttentionSpec::parse(&parent, 29)?;
        let mut shapes = n
            .input_values()
            .map(|v| logical_shape(g, v))
            .collect::<Result<Vec<_>>>()
            .ok()?;
        shapes[3] = vec![1, 1, rows, width];
        spec.supports_sparse_indexed(&shapes, rows, width)
            .then_some(Self {
                spec,
                indices,
                width,
            })
    }
}
struct Indexed;
impl KernelSpec for Indexed {
    type Op<'g> = Sparse;
    type Context = ();
    fn admits(&self, _: &Sparse, _: &()) -> bool {
        true
    }
}

pub(in crate::drift::graph) struct Route {
    pub scores: ValueId,
    pub channels: usize,
    pub k: usize,
    pub floor: f32,
}
pub(in crate::drift::graph) struct Shared {
    pub activation: ValueId,
    pub weights: ValueId,
    pub gate_scalar: ValueId,
    pub k: usize,
}
pub(in crate::drift::graph) struct Expert {
    pub bank: Node,
    pub route: Option<Route>,
    pub shared: Option<Shared>,
}
impl Expert {
    pub(in crate::drift::graph) fn call(
        n: &Node,
        r: Option<RouterProjection>,
        down: Option<(Q8ScalarGate, usize)>,
    ) -> Node {
        let mut call = private(
            n,
            if r.is_some() {
                "RoutedExpert"
            } else {
                "SharedDown"
            },
        );
        let mut inputs = n.inputs().to_vec();
        if let Some(r) = r {
            inputs[2] = Some(r.scores);
            inputs.pop();
            call.attributes
                .insert("router_floor".into(), Attribute::Float(r.floor));
        }
        if let Some((sh, _)) = down {
            inputs.extend([sh.activation, sh.weights, sh.gate_scalar].map(Some));
        }
        call.with_inputs(inputs)
    }
}
impl Operator<'_> for Expert {
    fn decode(g: &Graph, n: &Node) -> Option<Self> {
        if !header(g, n) || n.inputs().iter().any(Option::is_none) {
            return None;
        }
        let [Some(out)] = n.outputs() else {
            return None;
        };
        if g.value(*out).dtype() != DataType::Float32 {
            return None;
        }
        let mut bank = n.clone().with_domain(nxrt_ir::RUNTIME_DOMAIN);
        // The private v1 contract embeds the packed expert v1 schema.
        // Local version hints do not survive an ONNX round trip.
        bank.version = Some(1);
        bank.op_type = nxrt_ir::quantized_grouped::PACKED_EXPERT_MLP_OP.into();
        let mut ids = n.input_values().collect::<Vec<_>>();
        let routed = match n.op_type.as_str() {
            "RoutedExpert" => true,
            "SharedDown" => false,
            _ => return None,
        };
        let base = if routed { 5 } else { 6 };
        let shared = match ids.get(base..)? {
            [] if routed => None,
            &[activation, weights, gate_scalar] => {
                let x = logical_shape(g, activation).ok()?;
                let (&k, p) = x.split_last()?;
                let width = *logical_shape(g, *out).ok()?.last()?;
                if k == 0
                    || k % 32 != 0
                    || nxrt_ir::checked_numel(p) != Some(1)
                    || g.value(activation).dtype() != DataType::Float32
                    || g.value(weights).dtype() != DataType::Uint8
                    || g.value(gate_scalar).dtype() != DataType::Float32
                    || nxrt_ir::checked_numel(&logical_shape(g, gate_scalar).ok()?) != Some(1)
                    || nxrt_ir::checked_numel(&logical_shape(g, weights).ok()?)
                        != Some(width.checked_mul(k / 32)?.checked_mul(34)?)
                {
                    return None;
                }
                Some(Shared {
                    activation,
                    weights,
                    gate_scalar,
                    k,
                })
            }
            _ => return None,
        };
        ids.truncate(base);
        let route = if routed {
            let scores = ids[2];
            let [1, channels] = *logical_shape(g, scores).ok()?.as_slice() else {
                return None;
            };
            let floor = bank.attributes.remove("router_floor")?.as_float()?;
            let k = bank.attr("mixture_selections")?.as_int()?.try_into().ok()?;
            if !floor.is_finite() || floor <= 0. || g.value(scores).dtype() != DataType::Float32 {
                return None;
            }
            // Both virtual router ports are supplied by the score kernel.
            ids.push(scores);
            Some(Route {
                scores,
                channels,
                k,
                floor,
            })
        } else {
            None
        };
        bank = bank.with_inputs(ids.into_iter().map(Some).collect());
        if !crate::packed_grouped::accepts_graph(&bank)
            || logical_shape(g, bank.inputs()[0]?).ok()?.first() != Some(&1)
        {
            return None;
        }
        if let Some(r) = &route
            && !crate::packed_grouped::can_fuse_router(&bank, 1, r.channels, r.k, true)
        {
            return None;
        }
        if shared.is_some()
            && (bank.attr("down_format")?.as_str()?
                != nxrt_ir::dequantize_packed::Format::Q4K.name()
                || !(1..=8).contains(&bank.attr("mixture_selections")?.as_int()?))
        {
            return None;
        }
        Some(Self {
            bank,
            route,
            shared,
        })
    }
}
struct Mixture;
impl KernelSpec for Mixture {
    type Op<'g> = Expert;
    type Context = ();
    fn admits(&self, _: &Expert, _: &()) -> bool {
        true
    }
}
pub(super) fn select(g: &Graph, n: &Node) -> Option<Kernel> {
    match n.op_type.as_str() {
        "SparseAttention" => select_typed_node(&[Indexed], g, n, &()).map(|k| Kernel::Sparse(k.op)),
        "RoutedExpert" | "SharedDown" => {
            select_typed_node(&[Mixture], g, n, &()).map(|k| Kernel::Expert(Box::new(k.op)))
        }
        _ => None,
    }
}
