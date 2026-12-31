//! Recover only expert banks selected by the same TopK index value. No
//! materialization or initializer access is needed for weights or scales.
use super::region::{Region, select};
use super::*;
use DataType::{Float32, Int64, Uint8};
use nxrt_ir::Dim::Static as D;

pub struct SelectedExpertsFusion {
    pub domain: &'static str,
    pub floating: Option<&'static str>,
    pub packed: &'static str,
}
impl OptimizationPass for SelectedExpertsFusion {
    fn name(&self) -> &str {
        "SelectedExpertsFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> Result<()> {
        select(
            g,
            self.domain,
            "TopK",
            &["ReduceSum", "Reshape", "Cast"],
            |r, id| r.experts(id, self),
        )
    }
}
struct Bank {
    x: ValueId,
    weight: ValueId,
    bias: Option<ValueId>,
    quant: Option<Quant>,
}
struct Quant {
    scale: ValueId,
    zero: Option<ValueId>,
    bits: usize,
    block: usize,
}

impl Region<'_> {
    fn pair(&mut self, v: ValueId, name: &str) -> Option<(ValueId, ValueId)> {
        let [Some(a), Some(b)] = self.op(v, name, 0)?.inputs() else {
            return None;
        };
        Some((*a, *b))
    }
    fn axes(&mut self, v: ValueId, expected: &[usize]) -> Option<ValueId> {
        let (data, axes) = self.pair(v, "Unsqueeze")?;
        self.ints(axes, expected)?;
        Some(data)
    }
    fn float(&self, v: ValueId) -> Option<f32> {
        Some(f32::from_le_bytes(
            self.constant(v, Float32, &[])?.try_into().ok()?,
        ))
    }
    fn rows(&mut self, v: ValueId, ids: ValueId) -> Option<ValueId> {
        let (x, i) = self.pair(v, "Gather")?;
        (i == ids).then_some(x)
    }
    fn bank(&mut self, v: ValueId, ids: &mut Option<ValueId>, ty: DataType) -> Option<Bank> {
        let g = self.g;
        let (dot, bias) = if let Some((dot, b)) = self.pair(v, "Add") {
            (dot, Some(self.axes(b, &[3])?))
        } else {
            (v, None)
        };
        let (w, x) = self.pair(dot, "MatMul")?;
        let dq = self.op(w, "DequantizeLinear", 2);
        let (weight, quant) = if let Some(dq) = dq {
            let [Some(codes), Some(scale), Some(zero)] = dq.inputs() else {
                return None;
            };
            if ty != Float32 || dq.attr("axis")?.as_int() != Some(-1) {
                return None;
            }
            let block = usize::try_from(dq.attr("block_size")?.as_int()?).ok()?;
            if block < 16 || !block.is_power_of_two() {
                return None;
            }
            let (packed, bits, width) = self.unpack(*codes)?;
            let (weight, i) = self.pair(packed, "Gather")?;
            if ids.replace(i).is_some_and(|old| old != i)
                || g.value(weight)
                    .shape()
                    .last()?
                    .as_static()?
                    .checked_mul(8 / bits)?
                    != width
            {
                return None;
            }
            let blocks = width.div_ceil(block);
            let z = if let Some((mid, dims)) = self.pair(*zero, "Expand") {
                if self.constant(mid, Uint8, &[])? != [1 << (bits - 1)] {
                    return None;
                }
                if let Some(shape) = self.op(dims, "Shape", 0) {
                    if shape.inputs() != [Some(*scale)] {
                        return None;
                    }
                } else {
                    let extents = nxrt_ir::as_static_shape(g.value(*scale).shape())?;
                    self.ints(dims, &extents)?;
                }
                None
            } else {
                let (z, b, count) = self.unpack(*zero)?;
                if b != bits || count != blocks {
                    return None;
                }
                Some(self.rows(z, i)?)
            };
            (
                weight,
                Some(Quant {
                    scale: self.rows(*scale, i)?,
                    zero: z,
                    bits,
                    block,
                }),
            )
        } else {
            let raw = self.wide(w, ty)?;
            let (weight, i) = self.pair(raw, "Gather")?;
            if ids.replace(i).is_some_and(|old| old != i) {
                return None;
            }
            (weight, None)
        };
        let bias = if let Some(b) = bias {
            let raw = self.wide(b, ty)?;
            Some(self.rows(raw, (*ids)?)?)
        } else {
            None
        };
        Some(Bank {
            x,
            weight,
            bias,
            quant,
        })
    }
    fn gate_slice(
        &mut self,
        v: ValueId,
        start: usize,
        end: usize,
        stride: usize,
    ) -> Option<ValueId> {
        let [Some(data), Some(a), Some(b), Some(c), Some(d)] = self.op(v, "Slice", 0)?.inputs()
        else {
            return None;
        };
        for (&arg, want) in [a, b, c, d].into_iter().zip([start, end, 2, stride]) {
            self.ints(arg, &[want])?;
        }
        Some(*data)
    }
    fn activation(
        &mut self,
        hidden: ValueId,
        n: &mut Node,
        inter: usize,
    ) -> Option<(ValueId, Option<ValueId>)> {
        let mut linear = None;
        let (input, name) = if let Some((silu, linear_add)) = self.pair(hidden, "Mul") {
            let swish = self.op(silu, "Swish", 1)?;
            let [Some(clamped)] = swish.inputs() else {
                return None;
            };
            let (gate, limit) = self.pair(*clamped, "Min")?;
            let (clipped, beta) = self.pair(linear_add, "Add")?;
            let [Some(up), Some(lo), Some(hi)] = self.op(clipped, "Clip", 0)?.inputs() else {
                return None;
            };
            let max = self.float(limit)?;
            if self.float(*hi)? != max || self.float(*lo)? != -max {
                return None;
            }
            for (key, value) in [
                ("activation_alpha", swish.attr("alpha")?.as_float()?),
                ("swiglu_limit", max),
                ("activation_beta", self.float(beta)?),
            ] {
                n.attributes.insert(key.into(), Attribute::Float(value));
            }
            if self
                .g
                .value(gate)
                .producer()
                .is_some_and(|id| self.g.node(id).op_type == "Slice")
            {
                let twice = inter.checked_mul(2)?;
                let (fused, mode) = if let Some(raw) = self.gate_slice(gate, 0, twice, 2) {
                    if self.gate_slice(*up, 1, twice, 2)? != raw {
                        return None;
                    }
                    (raw, 1)
                } else {
                    let raw = self.gate_slice(gate, 0, inter, 1)?;
                    if self.gate_slice(*up, inter, twice, 1)? != raw {
                        return None;
                    }
                    (raw, 2)
                };
                n.attributes
                    .insert("swiglu_fusion".into(), Attribute::Int(mode));
                (fused, "swiglu")
            } else {
                linear = Some(*up);
                (gate, "swiglu")
            }
        } else if let Some(p) = self.op(hidden, "Gelu", 1) {
            if p.attr("approximate")?.as_str() != Some("tanh") {
                return None;
            }
            let [Some(x)] = p.inputs() else { return None };
            (*x, "gelu")
        } else if let Some(p) = self
            .op(hidden, "Swish", 0)
            .or_else(|| self.op(hidden, "Relu", 0))
        {
            let [Some(x)] = p.inputs() else { return None };
            (*x, if p.op_type == "Swish" { "silu" } else { "relu" })
        } else {
            (hidden, "identity")
        };
        n.attributes
            .insert("activation_type".into(), Attribute::String(name.into()));
        Some((input, linear))
    }
    fn route(
        &mut self,
        ids: ValueId,
        w: ValueId,
        n: &mut Node,
        ty: DataType,
    ) -> Option<(ValueId, Option<ValueId>)> {
        let g = self.g;
        let id = g.value(ids).producer()?;
        let top = g.node(id);
        let [Some(router), Some(k)] = top.inputs() else {
            return None;
        };
        let [Some(values), Some(indices)] = top.outputs() else {
            return None;
        };
        if *indices != ids
            || !top.is_default_domain()
            || top.op_type != "TopK"
            || !top.overload.is_empty()
            || top.has_runtime_artifact()
            || g.effective_opset(top) != Some(29)
            || top.attributes.len() != 1
            || top.attr("axis")?.as_int() != Some(1)
        {
            return None;
        }
        self.nodes.push(id);
        let k = i64::from_le_bytes(self.constant(*k, Int64, &[D(1)])?.try_into().ok()?);
        n.attributes.insert("k".into(), Attribute::Int(k));
        let (normalize, aggregation) = if let Some(softmax) = self.op(w, "Softmax", 1) {
            if softmax.inputs() != [Some(*values)] || softmax.attr("axis")?.as_int() != Some(1) {
                return None;
            }
            (true, None)
        } else {
            let (norm, weights) = if let Some(p) = self.op(w, "Where", 0) {
                let [Some(empty), Some(zero), Some(div)] = p.inputs() else {
                    return None;
                };
                let (sum, z) = self.pair(*empty, "Equal")?;
                let (w, denom) = self.pair(*div, "Div")?;
                let (addends, axis) = self.pair(sum, "ReduceSum")?;
                self.ints(axis, &[1])?;
                if z != *zero || self.float(z)? != 0. || sum != denom || addends != w {
                    return None;
                }
                (true, w)
            } else {
                (false, w)
            };
            let gather = self.op(weights, "GatherElements", 1)?;
            let [Some(table), Some(i)] = gather.inputs() else {
                return None;
            };
            if *i != ids || gather.attr("axis")?.as_int() != Some(1) {
                return None;
            }
            if !norm && let Some(softmax) = self.op(*table, "Softmax", 1) {
                if softmax.inputs() != [Some(*router)] || softmax.attr("axis")?.as_int() != Some(1)
                {
                    return None;
                }
                (false, None)
            } else {
                (norm, Some(*table))
            }
        };
        n.attributes.insert(
            "normalize_routing_weights".into(),
            Attribute::Int(i64::from(normalize)),
        );
        Some((self.wide(*router, ty)?, aggregation))
    }
    fn experts(
        mut self,
        id: NodeId,
        policy: &SelectedExpertsFusion,
    ) -> Option<(Vec<NodeId>, Node)> {
        let g = self.g;
        let last = g.node(id);
        let [Some(y)] = last.outputs() else {
            return None;
        };
        let ty = g.value(*y).dtype();
        let out = if ty == Float32 {
            *y
        } else {
            self.cast(*y, ty)?
        };
        let (sum, restore) = if let Some(r) = self.op(out, "Reshape", 1) {
            let [Some(sum), Some(shape)] = r.inputs() else {
                return None;
            };
            if r.attr("allowzero")?.as_int() != Some(1) {
                return None;
            }
            (*sum, Some(*shape))
        } else {
            (out, None)
        };
        let reduce = self.op(sum, "ReduceSum", 1)?;
        let [Some(product), Some(axes)] = reduce.inputs() else {
            return None;
        };
        self.ints(*axes, &[1, 3])?;
        if reduce.attr("keepdims")?.as_int() != Some(0) {
            return None;
        }
        let (result, weights) = self.pair(*product, "Mul")?;
        let w = self.axes(weights, &[2, 3])?;
        let mut ids = None;
        let down = self.bank(result, &mut ids, ty)?;
        let quant = down.quant.is_some();
        let mut node = last.clone();
        node.attributes.clear();
        node.op_type = if quant {
            policy.packed
        } else {
            policy.floating?
        }
        .into();
        node.set_domain(policy.domain);
        node.version = Some(1);
        let inter = g
            .value(down.weight)
            .shape()
            .last()?
            .as_static()?
            .checked_mul(down.quant.as_ref().map_or(1, |q| 8 / q.bits))?;
        let (first, linear) = self.activation(down.x, &mut node, inter)?;
        let up = self.bank(first, &mut ids, ty)?;
        let third = if let Some(l) = linear {
            let other = self.bank(l, &mut ids, ty)?;
            if other.x != up.x {
                return None;
            }
            Some(other)
        } else {
            None
        };
        let (router, aggregation) = self.route(ids?, w, &mut node, ty)?;
        if !quant && aggregation.is_some() {
            return None;
        }
        let flat = self.axes(up.x, &[1, 3])?;
        let x = if let Some(shape) = restore {
            let (x, dims) = self.pair(flat, "Reshape")?;
            let [_, _, D(h)] = g.value(x).shape() else {
                return None;
            };
            if !self
                .constant(dims, Int64, &[D(2)])?
                .iter()
                .copied()
                .eq([-1, *h as i64].into_iter().flat_map(i64::to_le_bytes))
            {
                return None;
            }
            if let Some(s) = self.op(shape, "Shape", 0) {
                if s.inputs() != [Some(x)] {
                    return None;
                }
            } else {
                self.ints(shape, &nxrt_ir::as_static_shape(g.value(x).shape())?)?
            }
            x
        } else {
            if g.value(flat).shape().len() != 2 {
                return None;
            }
            flat
        };
        let mut inputs = vec![None; 15];
        inputs[0] = Some(self.wide(x, ty)?);
        inputs[1] = Some(router);
        inputs[14] = aggregation;
        let format = down.quant.as_ref().map(|q| (q.bits, q.block));
        for (index, bank) in [Some(up), Some(down), third].into_iter().enumerate() {
            let Some(bank) = bank else { continue };
            if bank.quant.as_ref().map(|q| (q.bits, q.block)) != format {
                return None;
            }
            let pos = 2 + index * if quant { 3 } else { 2 };
            inputs[pos] = Some(bank.weight);
            if let Some(q) = bank.quant {
                inputs[pos + 1] = Some(q.scale);
                inputs[pos + 2] = bank.bias;
                inputs[11 + index] = q.zero;
            } else {
                inputs[pos + 1] = bank.bias
            }
        }
        if let Some((bits, block)) = format {
            node.attributes
                .insert("expert_weight_bits".into(), Attribute::Int(bits as i64));
            node.attributes
                .insert("block_size".into(), Attribute::Int(block as i64));
        }
        while inputs.last() == Some(&None) {
            inputs.pop();
        }
        node.set_inputs(inputs);
        if !crate::microsoft_lowering::experts::valid_geometry(g, &node, quant) {
            return None;
        }
        self.nodes.retain(|&key| key != id);
        Some((self.nodes, node))
    }
}
