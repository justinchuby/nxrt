//! Stream projections and residual writeback own their arithmetic order.
//! The gate offset counts logical elements in the unpartitioned input.
use super::*;
use crate::drift::stream_writeback::ProjectionTail;

nxrt_ir::define_operator!(pub(in crate::drift::graph) Tail,crate::drift::DRIFT_DOMAIN,"StreamTail",1,
 inputs [x,weights,residual],optional [],outputs [output],optional [],
 attributes [gate_first:i64="gate_first"=>return None,divisor_bits:i64="divisor_bits"=>-1,swish:i64="swish"=>0]);
nxrt_ir::define_operator!(pub(in crate::drift::graph) Write,crate::drift::DRIFT_DOMAIN,"Writeback",1,
 inputs [original,block,gates],optional [extra,second],outputs [output],optional [raw],
 attributes [order:i64="order"=>return None,gate_offset:i64="gate_offset"=>-1,divisor_bits:i64="divisor_bits"=>0,multiplier_bits:i64="multiplier_bits"=>0,epsilon:f32="epsilon"=>-1.]);

impl Tail {
    pub(in crate::drift::graph) fn encode(p: ProjectionTail) -> Node {
        let (divisor_bits, swish) = p
            .input_epilogue
            .map_or((-1, 0), |(d, s)| (i64::from(d), i64::from(s)));
        Self {
            x: p.x,
            weights: p.weights,
            residual: p.residual,
            output: p.output,
            gate_first: i64::from(p.gate_first),
            divisor_bits,
            swish,
        }
        .into_node()
    }
    fn decode(self, g: &Graph) -> Option<ProjectionTail> {
        let Self {
            x,
            weights,
            residual,
            output,
            gate_first,
            divisor_bits,
            swish,
        } = self;
        let input_epilogue = match (divisor_bits, swish) {
            (-1, 0) => None,
            (d, 0 | 1) => Some((divisor(d)?, swish == 1)),
            _ => return None,
        };
        if !matches!(gate_first, 0 | 1) {
            return None;
        }
        ProjectionTail::from_ports(
            g,
            [x, weights, residual, output],
            input_epilogue,
            gate_first == 1,
        )
    }
}
fn divisor(bits: i64) -> Option<u32> {
    let d = u32::try_from(bits).ok()?;
    let f = f32::from_bits(d);
    (f.is_finite() && f != 0.).then_some(d)
}
impl Write {
    pub(in crate::drift::graph) fn encode(
        n: &Node,
        wb: plan::Writeback,
        expose: bool,
    ) -> Option<Node> {
        let original = n.inputs()[0]?;
        let block = wb.combined.or(n.inputs()[1])?;
        let other = if wb.combined.is_none() {
            n.inputs().get(3).copied().flatten()
        } else {
            None
        };
        let (gates, gate_offset, divisor_bits, multiplier_bits) =
            wb.gate.map_or((n.inputs()[2]?, -1, 0, 0), |(v, s, d, m)| {
                (v, 4 * i64::from(s), i64::from(d), i64::from(m))
            });
        let y = n.outputs()[0]?;
        let (output, raw, extra, second, epsilon) = match wb.rms {
            Some(r) => (
                r.output,
                expose.then_some(y),
                Some(r.scale),
                other,
                r.epsilon,
            ),
            None => (y, None, other, None, -1.),
        };
        let order = n.attr("order")?.as_int()?;
        let op = Self {
            original,
            block,
            gates,
            extra,
            second,
            output,
            raw,
            order,
            gate_offset,
            divisor_bits,
            multiplier_bits,
            epsilon,
        };
        let inputs = [Some(original), Some(block), Some(gates), extra, second]
            .into_iter()
            .flatten()
            .map(Some)
            .collect();
        let outputs = [Some(output), raw]
            .into_iter()
            .flatten()
            .map(Some)
            .collect();
        Some(op.into_node().with_inputs(inputs).with_outputs(outputs))
    }
    pub(in crate::drift::graph) fn blocks(self) -> (Option<ValueId>, Option<ValueId>) {
        if self.epsilon >= 0. {
            (self.extra, self.second)
        } else {
            (None, self.extra)
        }
    }
    fn valid(self, g: &Graph) -> Option<()> {
        let n = self.into_node();
        for v in n.input_values().chain(n.output_values()) {
            if g.value(v).dtype() != DataType::Float32 {
                return None;
            }
            tensor(g, v).ok()?;
        }
        let [b, h, t, c] = tensor(g, self.output).ok()?.shape();
        if !(0..=3).contains(&self.order)
            || c <= 0
            || c % 16 != 0
            || tensor(g, self.original).ok()?.shape() != [b, h, t, c]
        {
            return None;
        }
        let (scale, other) = self.blocks();
        for v in [Some(self.block), other].into_iter().flatten() {
            if tensor(g, v).ok()?.shape() != [b, h, t, c / 4] {
                return None;
            }
        }
        let gate_width = if self.gate_offset == -1 {
            if self.divisor_bits != 0 || self.multiplier_bits != 0 {
                return None;
            }
            4
        } else {
            divisor(self.divisor_bits)?;
            if [b, h, t] != [1, 1, 1]
                || self.gate_offset < 0
                || self.gate_offset % 4 != 0
                || !f32::from_bits(self.multiplier_bits.try_into().ok()?).is_finite()
            {
                return None;
            }
            i32::try_from(self.gate_offset).ok()?.checked_add(4)?
        };
        if tensor(g, self.gates).ok()?.shape() != [b, h, t, gate_width] {
            return None;
        }
        if let Some(v) = scale {
            if !self.epsilon.is_finite()
                || b != 1
                || h != 1
                || c > 8192
                || !matches!(tensor(g,v).ok()?.shape(), [1,1,1,w] if w==c)
                    && tensor(g, v).ok()?.shape() != [1, 1, 4, c / 4]
            {
                return None;
            }
            if let Some(raw) = self.raw
                && tensor(g, raw).ok()?.shape() != [b, h, t, c]
            {
                return None;
            }
        } else if self.epsilon != -1. || self.second.is_some() || self.raw.is_some() {
            return None;
        }
        Some(())
    }
}
struct Project;
impl nxrt_ep_api::registry::KernelSpec for Project {
    type Op<'g> = Tail;
    type Context = Graph;
    fn admits(&self, p: &Tail, g: &Graph) -> bool {
        p.decode(g).is_some()
    }
}
struct Update;
impl nxrt_ep_api::registry::KernelSpec for Update {
    type Op<'g> = Write;
    type Context = Graph;
    fn admits(&self, p: &Write, g: &Graph) -> bool {
        p.valid(g).is_some()
    }
}
pub(super) fn select(g: &Graph, n: &Node) -> Option<Kernel> {
    match n.op_type.as_str() {
        "StreamTail" => select_typed_node(&[Project], g, n, g)?
            .op
            .decode(g)
            .map(Kernel::Tail),
        "Writeback" => select_typed_node(&[Update], g, n, g).map(|k| Kernel::Write(k.op)),
        _ => None,
    }
}
