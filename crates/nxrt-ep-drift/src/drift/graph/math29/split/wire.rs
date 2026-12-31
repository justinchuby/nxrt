//! Logical gate order and rounding survive serialization. Register tiles and
//! temporary packed shapes are selected again on the execution device.
use super::*;
use nxrt_ep_api::registry::{KernelSpec, select_typed_node};
use nxrt_ir::gemm::GemmGeometry;
nxrt_ir::define_operator!(pub(in crate::drift::graph) Split,crate::drift::DRIFT_DOMAIN,"SplitGLU",1,
 inputs [input],optional [bias],outputs [output],optional [],
 attributes [activation:i64="activation"=>return None,alpha:f32="alpha"=>1.,second:i64="second"=>0]);
nxrt_ir::define_operator!(pub(in crate::drift::graph) Projected,crate::drift::DRIFT_DOMAIN,"ProjectedGLU",1,
 inputs [input,weights],optional [bias],outputs [output],optional [],
 attributes [activation:i64="activation"=>return None,alpha:f32="alpha"=>1.,second:i64="second"=>0]);

#[derive(Clone, Copy)]
pub(in crate::drift::graph) struct Spec {
    input: ValueId,
    weights: Option<ValueId>,
    bias: Option<ValueId>,
    output: ValueId,
    activation: i64,
    alpha: f32,
    second: i64,
}
impl From<Split> for Spec {
    fn from(v: Split) -> Self {
        Self {
            input: v.input,
            weights: None,
            bias: v.bias,
            output: v.output,
            activation: v.activation,
            alpha: v.alpha,
            second: v.second,
        }
    }
}
impl From<Projected> for Spec {
    fn from(v: Projected) -> Self {
        Self {
            input: v.input,
            weights: Some(v.weights),
            bias: v.bias,
            output: v.output,
            activation: v.activation,
            alpha: v.alpha,
            second: v.second,
        }
    }
}
impl Gate {
    pub(in crate::drift::graph) fn spec(&self) -> Spec {
        let (activation, alpha) = match self.math {
            Math::SwiGlu { alpha } => (0, alpha),
            Math::GeGlu { tanh } => (1 + i64::from(tanh), 1.),
            _ => unreachable!("only SwiGLU and GeGLU are split"),
        };
        Spec {
            input: self.projection.map_or(self.input, |p| p.x),
            weights: self.projection.map(|p| p.weights),
            bias: self.bias,
            output: self.output,
            activation,
            alpha,
            second: i64::from(self.offset != 0),
        }
    }
}
impl Spec {
    pub(in crate::drift::graph) fn call(self) -> Node {
        let Self {
            input,
            weights,
            bias,
            output,
            activation,
            alpha,
            second,
        } = self;
        let node = if let Some(weights) = weights {
            Projected {
                input,
                weights,
                bias,
                output,
                activation,
                alpha,
                second,
            }
            .into_node()
        } else {
            Split {
                input,
                bias,
                output,
                activation,
                alpha,
                second,
            }
            .into_node()
        };
        node.with_inputs(
            std::iter::once(input)
                .chain(weights)
                .chain(bias)
                .map(Some)
                .collect(),
        )
    }
    pub(super) fn decode(self, g: &Graph, scratch: usize) -> Option<Gate> {
        let Self {
            input,
            weights,
            bias,
            output,
            activation,
            alpha,
            second,
        } = self;
        let math = match activation {
            0 if alpha.is_finite() => Math::SwiGlu { alpha },
            1 | 2 if alpha == 1. => Math::GeGlu {
                tanh: activation == 2,
            },
            _ => return None,
        };
        let dtype = g.try_value(output)?.dtype();
        crate::elementwise::narrow_format(dtype)?;
        let layout = nxrt_optimizer::layout::LayoutAnalysis::new(g);
        for id in [input, output].into_iter().chain(weights).chain(bias) {
            if g.try_value(id)?.dtype() != dtype {
                return None;
            }
            layout.select(id, &[nxrt_ir::LayoutConstraint::Contiguous])?;
            let size = nxrt_ir::checked_numel(&logical_shape(g, id).ok()?)?;
            if size == 0
                || size >= i32::MAX as usize
                || tensor(g, id).ok()?.shape() != [1, 1, 1, size.div_ceil(2) as i32]
            {
                return None;
            }
        }
        let mut packed = logical_shape(g, output).ok()?;
        let width = *packed.last()?;
        let count = nxrt_ir::checked_numel(&packed).filter(|n| *n <= i32::MAX as usize / 2)?;
        let offset = match second {
            0 => 0,
            1 => width,
            _ => return None,
        };
        *packed.last_mut()? = width * 2;
        if bias.is_some_and(|b| !half_projection::channel_bias(g.value(b), packed.len(), width * 2))
        {
            return None;
        }
        let a = logical_shape(g, input).ok()?;
        let projection = if let Some(w) = weights {
            let b = logical_shape(g, w).ok()?;
            let geo = GemmGeometry::new(&a, &b, false, true, true).ok()?;
            geo.validate_output(&a, &b, &packed).ok()?;
            let tile = half_projection::projection_tile(geo.rows, geo.k, geo.n, scratch)
                .and_then(|tile| gate_tile(geo.rows, width, tile, scratch))
                .unwrap_or(0);
            Some(Product {
                x: input,
                weights: w,
                k: geo.k,
                tile,
            })
        } else {
            if a != packed {
                return None;
            }
            None
        };
        Some(Gate {
            input,
            bias,
            output,
            width,
            offset,
            count,
            math,
            projection,
        })
    }
    pub(in crate::drift::graph) fn emit(
        self,
        g: &Graph,
        n: &Node,
        builder: &mut Builder,
        values: &mut HashMap<ValueId, Value>,
        scratch: usize,
        enabled: impl Fn() -> bool,
    ) -> Result<bool> {
        let gate = self.decode(g, scratch).ok_or_else(|| {
            unsupported(
                n,
                "expected two equal narrow gate halves and optional transposed projection",
            )
        })?;
        let fused = *nxrt_ep_api::registry::select_kernel(&[true, false], |&fused| {
            !fused || (gate.projection.is_none_or(|p| p.tile > 0) && enabled())
        })
        .expect("separate GLU always available")
        .implementation;
        let result = if fused {
            gate.emit(g, builder, values)?
        } else {
            gate.separate(g, n, builder, values)?
        };
        values.insert(self.output, result);
        Ok(fused)
    }
}
impl Gate {
    fn separate(
        &self,
        g: &Graph,
        n: &Node,
        builder: &mut Builder,
        values: &mut HashMap<ValueId, Value>,
    ) -> Result<Value> {
        let x = bind_value(g, builder, values, self.input)?;
        let dtype = g.value(self.output).dtype();
        let shape = logical_shape(g, self.output)?;
        let mut packed = shape.clone();
        *packed.last_mut().unwrap() = self.width * 2;
        let target = Tensor::new([1, 1, 1, self.count as i32], Scalar::I32)?;
        let mut data = if let Some(p) = self.projection {
            let w = bind_value(g, builder, values, p.weights)?;
            let geo = GemmGeometry::new(
                &logical_shape(g, p.x)?,
                &logical_shape(g, p.weights)?,
                false,
                true,
                true,
            )
            .map_err(|e| unsupported(n, e))?;
            half_projection::Projection::transposed(dtype).emit_dense(
                n,
                builder,
                &[x, w],
                geo,
                target,
                false,
            )?
        } else {
            x
        };
        if let Some(b) = self.bias {
            let bias = bind_value(g, builder, values, b)?;
            data = operators::packed_binary_dense(
                builder,
                n,
                [(&packed, &data), (&logical_shape(g, b)?, &bias)],
                (&packed, target, dtype),
                false,
                crate::ADD_CODE,
            )?;
        }
        let mut plan = shape
            .iter()
            .map(|&count| nxrt_ep_api::slice::SliceAxisPlan {
                start: 0,
                step: 1,
                count,
            })
            .collect::<Vec<_>>();
        let parts = [self.offset, self.width - self.offset].map(|start| {
            plan.last_mut().unwrap().start = start as i64;
            half_layout::slice(
                builder,
                &data,
                &packed,
                &shape,
                &plan,
                tensor(g, self.output)?,
            )
        });
        let [a, b] = parts;
        super::super::emit(
            g,
            builder,
            n,
            &[a?, b?],
            self.output,
            Operation::Standard(self.math),
        )
    }
}
struct Plain;
struct ProductKernel;
impl KernelSpec for Plain {
    type Op<'g> = Split;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Split, g: &Graph) -> bool {
        Spec::from(*op).decode(g, 0).is_some()
    }
}
impl KernelSpec for ProductKernel {
    type Op<'g> = Projected;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Projected, g: &Graph) -> bool {
        Spec::from(*op).decode(g, 0).is_some()
    }
}
pub(in crate::drift::graph) fn select(g: &Graph, n: &Node) -> Option<Spec> {
    match n.op_type.as_str() {
        "SplitGLU" => select_typed_node(&[Plain], g, n, g).map(|s| s.op.into()),
        "ProjectedGLU" => select_typed_node(&[ProductKernel], g, n, g).map(|s| s.op.into()),
        _ => None,
    }
}
pub(crate) struct FuseSplitGlu;
impl OptimizationPass for FuseSplitGlu {
    fn name(&self) -> &str {
        "DriftSplitGluFusion"
    }
    fn run(&self, g: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
        if !g
            .nodes()
            .values()
            .any(|n| matches!(n.op_type.as_str(), "SwiGLU" | "GeGLU"))
            || has_symbolic_shapes(g)
        {
            return Ok(());
        }
        let Ok(order) = g.topological_order() else {
            return Ok(());
        };
        let mut sel = selection::Selection::new(g, &order);
        let matches = schedule(g, &mut HashSet::new(), usize::MAX, &mut sel, |gate| {
            g.outputs().contains(&gate.output)
                && g.consumers(gate.output).is_empty()
                && fixed::unique_inputs(&gate.spec().call())
        });
        if !matches.is_empty() {
            *g = sel
                .rewrite_specialized::<emission::private::Kind, _>(
                    [],
                    |_| {
                        order
                            .iter()
                            .filter_map(|id| matches.get(id).map(|gate| (*id, gate.spec().call())))
                            .collect::<Vec<_>>()
                    },
                    fixed::encoded_parameter,
                )?
                .finish()?
                .into_owned();
        }
        Ok(())
    }
}
