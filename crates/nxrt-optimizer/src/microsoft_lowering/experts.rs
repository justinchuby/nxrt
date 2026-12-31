//! Standard TopK routing and selected expert projections. Gather precedes
//! every widening or unpack operation so unused banks stay cold.
use super::*;
use DataType::{Float32, Int64, Uint8};
use Dim::Static as D;
use nxrt_ir::moe::{Activation, MoeActivationAttributes};

#[derive(Clone, Copy)]
struct Projection {
    weight: ValueId,
    bias: Option<ValueId>,
    quant: Option<Quant>,
    width: usize,
    input: usize,
}
#[derive(Clone, Copy)]
struct Quant {
    scales: ValueId,
    zero: Option<ValueId>,
    bits: i64,
    block: usize,
}
struct Experts {
    data: ValueId,
    router: ValueId,
    aggregation: Option<ValueId>,
    y: ValueId,
    up: Projection,
    down: Projection,
    linear: Option<Projection>,
    attrs: MoeActivationAttributes,
    k: usize,
    normalize: bool,
}
impl Experts {
    fn parse(g: &Graph, n: &Node, quant: bool) -> Option<Self> {
        let at = |i: usize| n.inputs().get(i).copied().flatten();
        let attr =
            |name: &str, default| n.attr(name).and_then(Attribute::as_int).unwrap_or(default);
        if n.inputs()
            .iter()
            .skip(if quant { 15 } else { 8 })
            .any(Option::is_some)
            || n.attributes.iter().any(|(key, v)| match key.as_str() {
                "k" | "block_size" | "expert_weight_bits" | "swiglu_fusion" => v.as_int().is_none(),
                "normalize_routing_weights" => !matches!(v.as_int(), Some(0 | 1)),
                "use_sparse_mixer" => v.as_int() != Some(0),
                "activation_type" | "activation_alpha" | "activation_beta" | "swiglu_limit" => {
                    false
                }
                "weights_prepacked" if quant => v.as_int() != Some(0),
                "quant_type" if quant => v.as_str() != Some("int"),
                _ => true,
            })
        {
            return None;
        }
        let attrs = MoeActivationAttributes::from_node(n).ok()?;
        let [Some(y)] = n.outputs() else { return None };
        let (data, router) = (at(0)?, at(1)?);
        let dtype = g.value(data).dtype();
        let [_, D(e)] = g.value(router).shape() else {
            return None;
        };
        let hidden = g.value(data).shape().last()?.as_static()?;
        if hidden == 0
            || !matches!(g.value(data).shape().len(), 2 | 3)
            || !is_standard_compute_float(dtype)
            || (quant && dtype != Float32)
            || g.value(router).dtype() != dtype
        {
            return None;
        }
        let k = usize::try_from(attr("k", 1)).ok()?;
        let bits = attr("expert_weight_bits", 4);
        let block = usize::try_from(attr("block_size", 0)).ok()?;
        if k == 0
            || k > *e
            || (quant && (!matches!(bits, 1 | 2 | 4 | 8) || block < 16 || !block.is_power_of_two()))
            || (!quant && block != 0)
        {
            return None;
        }
        let lanes = if quant { 8 / bits as usize } else { 1 };
        let bank = |idx: usize| -> Option<Projection> {
            let slot = 2 + idx * if quant { 3 } else { 2 };
            let weight = at(slot)?;
            let [D(experts), D(width), D(bytes)] = g.value(weight).shape() else {
                return None;
            };
            let input = bytes.checked_mul(lanes)?;
            if experts != e
                || *width == 0
                || input == 0
                || g.value(weight).dtype() != if quant { Uint8 } else { dtype }
            {
                return None;
            }
            let bias = at(slot + if quant { 2 } else { 1 });
            if bias.is_some_and(|b| {
                g.value(b).dtype() != dtype || g.value(b).shape() != [D(*e), D(*width)]
            }) {
                return None;
            }
            let quant = if quant {
                let scales = at(slot + 1)?;
                let zero = at(11 + idx);
                let blocks = input.div_ceil(block);
                if g.value(scales).dtype() != Float32
                    || g.value(scales).shape() != [D(*e), D(*width), D(blocks)]
                    || zero.is_some_and(|v| {
                        g.value(v).dtype() != Uint8
                            || g.value(v).shape() != [D(*e), D(*width), D(blocks.div_ceil(lanes))]
                    })
                {
                    return None;
                }
                Some(Quant {
                    scales,
                    zero,
                    bits,
                    block,
                })
            } else {
                None
            };
            Some(Projection {
                weight,
                bias,
                quant,
                width: *width,
                input,
            })
        };
        let (up, down) = (bank(0)?, bank(1)?);
        let linear = if at(if quant { 8 } else { 6 }).is_some() {
            Some(bank(2)?)
        } else {
            None
        };
        let separate = attrs.activation == Activation::Swiglu && attrs.swiglu_fusion == 0
            || attrs.activation == Activation::Silu && linear.is_some();
        if separate != linear.is_some()
            || (linear.is_none()
                && if quant {
                    [9, 10, 13].iter().any(|&i| at(i).is_some())
                } else {
                    at(7).is_some()
                })
            || linear.is_some_and(|p| p.input != hidden || p.width != down.input)
            || up.input != hidden
            || down.width != hidden
            || up.width
                != down
                    .input
                    .checked_mul(if attrs.swiglu_fusion != 0 { 2 } else { 1 })?
        {
            return None;
        }
        let aggregation = at(14);
        if aggregation.is_some_and(|v| {
            g.value(v).dtype() != Float32 || g.value(v).shape() != g.value(router).shape()
        }) {
            return None;
        }
        Some(Self {
            data,
            router,
            aggregation,
            y: *y,
            up,
            down,
            linear,
            attrs,
            k,
            normalize: attr("normalize_routing_weights", 0) == 1,
        })
    }
}

fn axis(axis: i64) -> HashMap<String, Attribute> {
    HashMap::from([("axis".into(), Attribute::Int(axis))])
}
impl Builder<'_> {
    fn elementwise(&mut self, op: &str, args: &[ValueId]) -> ValueId {
        self.op(
            op,
            args,
            Float32,
            self.g.value(args[0]).shape().to_vec(),
            HashMap::new(),
        )
    }
    fn float(&mut self, x: f32) -> ValueId {
        self.scalar(Float32, x.to_le_bytes().to_vec())
    }
    fn expert(&mut self, p: Projection, x: ValueId, ids: ValueId) -> ValueId {
        let w = self.rows(p.weight, ids);
        let w = if let Some(q) = p.quant {
            let codes = self.unpack(w, q.bits, p.input);
            let scales = self.rows(q.scales, ids);
            let zp = if let Some(z) = q.zero {
                let z = self.rows(z, ids);
                self.unpack(z, q.bits, p.input.div_ceil(q.block))
            } else {
                self.midpoint(scales, q.bits)
            };
            self.op(
                "DequantizeLinear",
                &[codes, scales, zp],
                Float32,
                self.g.value(codes).shape().to_vec(),
                HashMap::from([
                    ("axis".into(), Attribute::Int(-1)),
                    ("block_size".into(), Attribute::Int(q.block as i64)),
                ]),
            )
        } else {
            self.wide(w)
        };
        let mut shape = self.g.value(ids).shape().to_vec();
        shape.extend([D(p.width), D(1)]);
        let dot = self.op("MatMul", &[w, x], Float32, shape, HashMap::new());
        if let Some(bias) = p.bias {
            let selected = self.rows(bias, ids);
            let selected = self.wide(selected);
            let column = self.batch_axes(selected, &[3]);
            self.elementwise("Add", &[dot, column])
        } else {
            dot
        }
    }
    fn activate(&mut self, s: &Experts, x: ValueId, ids: ValueId) -> ValueId {
        let p = self.expert(s.up, x, ids);
        let a = s.attrs;
        if s.linear.is_none() && a.swiglu_fusion == 0 {
            return match a.activation {
                Activation::Gelu => self.op(
                    "Gelu",
                    &[p],
                    Float32,
                    self.g.value(p).shape().to_vec(),
                    HashMap::from([("approximate".into(), Attribute::String("tanh".into()))]),
                ),
                Activation::Relu => self.elementwise("Relu", &[p]),
                Activation::Silu => self.elementwise("Swish", &[p]),
                Activation::Identity => p,
                Activation::Swiglu => unreachable!("validated separate gate"),
            };
        }
        let (gate, linear) = if let Some(linear) = s.linear {
            (p, self.expert(linear, x, ids))
        } else {
            let inter = s.down.input;
            let step = if a.swiglu_fusion == 1 { 2 } else { 1 };
            let mut part = |start: usize, end: usize| {
                let [start, end, axis, stride] = [start, end, 2, step].map(|v| self.ints(&[v]));
                let mut shape = self.g.value(p).shape().to_vec();
                shape[2] = D(inter);
                self.op(
                    "Slice",
                    &[p, start, end, axis, stride],
                    Float32,
                    shape,
                    HashMap::new(),
                )
            };
            (
                part(0, step * inter),
                part(if step == 2 { 1 } else { inter }, 2 * inter),
            )
        };
        let lo = self.float(-a.swiglu_limit);
        let hi = self.float(a.swiglu_limit);
        let beta = self.float(a.activation_beta);
        let gate = self.elementwise("Min", &[gate, hi]);
        let gate = self.op(
            "Swish",
            &[gate],
            Float32,
            self.g.value(gate).shape().to_vec(),
            HashMap::from([("alpha".into(), Attribute::Float(a.activation_alpha))]),
        );
        let linear = self.elementwise("Clip", &[linear, lo, hi]);
        let linear = self.elementwise("Add", &[linear, beta]);
        self.elementwise("Mul", &[gate, linear])
    }
    fn routes(&mut self, s: &Experts) -> (ValueId, ValueId) {
        let r = self.wide(s.router);
        let shape = vec![self.g.value(r).shape()[0], D(s.k)];
        let k = self.ints(&[s.k]);
        let selected = self.g.create_value(Float32, shape.clone());
        let ids = self.g.create_value(Int64, shape.clone());
        self.emitted.insert(self.g.insert_node(make_default_node(
            "TopK",
            vec![Some(r), Some(k)],
            vec![Some(selected), Some(ids)],
            axis(1),
            String::new(),
        )));
        let weights = if let Some(agg) = s.aggregation {
            let w = self.op(
                "GatherElements",
                &[agg, ids],
                Float32,
                shape.clone(),
                axis(1),
            );
            if s.normalize {
                let axis = self.ints(&[1]);
                let sum = self.op(
                    "ReduceSum",
                    &[w, axis],
                    Float32,
                    vec![shape[0], D(1)],
                    HashMap::new(),
                );
                let zero = self.float(0.);
                let empty = self.op(
                    "Equal",
                    &[sum, zero],
                    DataType::Bool,
                    vec![shape[0], D(1)],
                    HashMap::new(),
                );
                let norm = self.elementwise("Div", &[w, sum]);
                self.op(
                    "Where",
                    &[empty, zero, norm],
                    Float32,
                    shape,
                    HashMap::new(),
                )
            } else {
                w
            }
        } else if s.normalize {
            self.op("Softmax", &[selected], Float32, shape, axis(1))
        } else {
            let full = self.op(
                "Softmax",
                &[r],
                Float32,
                self.g.value(r).shape().to_vec(),
                axis(1),
            );
            self.op("GatherElements", &[full, ids], Float32, shape, axis(1))
        };
        (ids, weights)
    }
}
pub(super) fn lower(
    g: &mut Graph,
    id: NodeId,
    _: &HashSet<ValueId>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    let Some(s) = Experts::parse(g, g.node(id), g.node(id).op_type == "QMoE") else {
        return false;
    };
    let name = g.node(id).name.clone();
    let dtype = g.value(s.data).dtype();
    let mut b = Builder { g, emitted };
    let (ids, w) = b.routes(&s);
    let rows = b.g.value(ids).shape()[0];
    let x = b.wide(s.data);
    let mut flat = x;
    if b.g.value(x).shape().len() == 3 {
        let dims = b.signed_ints([-1, s.up.input as i64].into_iter());
        flat = b.op(
            "Reshape",
            &[x, dims],
            Float32,
            vec![rows, D(s.up.input)],
            HashMap::new(),
        );
    }
    let columns = b.batch_axes(flat, &[1, 3]);
    let hidden = b.activate(&s, columns, ids);
    let down = b.expert(s.down, hidden, ids);
    let coefficients = b.batch_axes(w, &[2, 3]);
    let weighted = b.elementwise("Mul", &[down, coefficients]);
    let axes = b.ints(&[1, 3]);
    let mut last = make_default_node(
        "ReduceSum",
        vec![Some(weighted), Some(axes)],
        vec![Some(s.y)],
        HashMap::from([("keepdims".into(), Attribute::Int(0))]),
        String::new(),
    );
    if flat != x {
        let result = b.g.create_value(Float32, vec![rows, D(s.up.input)]);
        last.set_outputs(vec![Some(result)]);
        b.emitted.insert(b.g.insert_node(last));
        let dims = b.op("Shape", &[x], Int64, vec![D(3)], HashMap::new());
        last = make_default_node(
            "Reshape",
            vec![Some(result), Some(dims)],
            vec![Some(s.y)],
            HashMap::from([("allowzero".into(), Attribute::Int(1))]),
            String::new(),
        );
    }
    if dtype != Float32 {
        let result = create_typed_value_like(b.g, x, Float32);
        last.set_outputs(vec![Some(result)]);
        b.emitted.insert(b.g.insert_node(last));
        last = cast_node(result, s.y, dtype, String::new());
    }
    last.name = name;
    b.emitted.insert(b.g.replace_node(id, last));
    true
}

pub(crate) fn valid_geometry(g: &Graph, n: &Node, quant: bool) -> bool {
    Experts::parse(g, n, quant).is_some()
}
