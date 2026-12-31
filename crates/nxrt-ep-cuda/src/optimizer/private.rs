//! Native-only CUDA calls. A wire call describes arithmetic, never permission
//! to use a device pointer or an executable captured in a different session.
use super::*;
use crate::kernels::{half_weight_matmul, normalization::FP32_RESIDUAL_RMS_OP};
use nxrt_ep_api::registry::{KernelSpec, select_typed_node};
use nxrt_ir::Shape;

// Each row declares the wire name, required input prefix, serialized
// slot range (including holes), output count and workspace policy. The
// decoder and exact registry share this list. Factory binding is exhaustive.
macro_rules! arithmetic_calls {
    ($($op:ident, $name:expr, $prefix:literal, $min:literal ..= $max:literal, $outputs:literal, $workspace:ident;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum StandaloneCudaRewrite { $($op,)* }

        impl StandaloneCudaRewrite {
            pub(crate) fn register(
                reg: &mut nxrt_ep_api::OpRegistry,
                mut factory: impl FnMut(Self) -> Box<dyn nxrt_ep_api::KernelFactory>,
            ) {
                use nxrt_ep_api::registry::{CallSignature, Exposure};
                $(reg.register_exact(
                    nxrt_ep_api::OpKey::new($name, CUDA_DOMAIN, 1),
                    CallSignature::new($prefix..=$max, $outputs..=$outputs)
                        .min_input_slots($min)
                        .checked(Self::matches),
                    Exposure::Native,
                    nxrt_ep_api::WorkspacePlanning::$workspace,
                    factory(Self::$op),
                );)*
            }

            fn signature(n: &Node) -> Option<Self> {
                match n.op_type.as_str() {
                    $(name if name == $name
                        && ($min..=$max).contains(&n.inputs().len())
                        && n.inputs()[..$prefix].iter().all(Option::is_some)
                        && n.outputs().len() == $outputs => Some(Self::$op),)*
                    _ => None,
                }
            }
        }
    };
}

arithmetic_calls! {
    RoundedRsqrt, RSQRT_OP, 1, 1..=1, 1, None;
    RoundedL2, L2_OP, 1, 1..=1, 1, None;
    NarrowSilu, DECOMPOSED_SILU_OP, 1, 1..=1, 1, None;
    SiluMul, SILU_MUL_OP, 2, 2..=2, 1, None;
    GateUpQ4, GATE_UP_OP, 5, 5..=8, 1, Metadata;
    Projection, projection::OP, 3, 6..=7, 1, Metadata;
    GatedLinear, gates::OP, 3, 6..=8, 2, Metadata;
    HalfWeight, half_weight_matmul::OP, 2, 2..=2, 1, Metadata;
    MatMulBias, "FusedMatMulBias", 3, 3..=3, 1, Metadata;
    GemmRelu, "FusedGemm", 3, 3..=3, 1, Metadata;
    NarrowRms, "SimplifiedLayerNormalization", 2, 2..=2, 1, None;
    SkipRms, "SkipSimplifiedLayerNormalization", 3, 3..=3, 4, Metadata;
    ResidualRms, FP32_RESIDUAL_RMS_OP, 3, 3..=3, 2, None;
    BiasGelu, "BiasGelu", 2, 2..=2, 1, None;
    FastGelu, "FastGelu", 2, 2..=2, 1, None;
}

// Input metadata may omit the reserved gamma hole. The final two
// zero-point ports are always both present or both absent.
fn gate_shape(n: &Node) -> Option<(usize, usize)> {
    let k = usize::try_from(n.attr("K")?.as_int()?).ok()?;
    let width = usize::try_from(n.attr("N")?.as_int()?).ok()?;
    if k == 0
        || width == 0
        || n.attr("bits")?.as_int()? != 4
        || n.attr("block_size")?.as_int()? != 32
    {
        return None;
    }
    width.checked_mul(k.div_ceil(32))?.checked_mul(16)?;
    Some((k, width))
}

pub(super) fn scale_shape(s: &[Dim], rows: usize, cols: usize) -> bool {
    s == [Dim::Static(rows), Dim::Static(cols)]
        || rows
            .checked_mul(cols)
            .is_some_and(|size| s == [Dim::Static(size)])
}

pub(super) fn projection_shape(
    k: usize,
    width: usize,
    w: &[Dim],
    scales: &[Dim],
    zp: Option<&[Dim]>,
) -> bool {
    let blocks = k.div_ceil(32);
    k > 0
        && width > 0
        && width
            .checked_mul(blocks)
            .and_then(|x| x.checked_mul(16))
            .is_some()
        && w == [Dim::Static(width), Dim::Static(blocks), Dim::Static(16)]
        && scale_shape(scales, width, blocks)
        && zp.is_none_or(|shape| scale_shape(shape, width, blocks.div_ceil(2)))
}

fn gate_inputs(node: &Node, s: &[Shape], t: &[DataType]) -> bool {
    let Some((k, width)) = gate_shape(node) else {
        return false;
    };
    let gamma = node.inputs().get(5).is_some_and(Option::is_some);
    let asymmetric = node.inputs().len() == 8;
    if s.len() != t.len()
        || (s.len() != node.input_values().count() && s.len() != node.inputs().len())
        || !DECOMPOSED_SILU_DTYPES.contains(&t[0])
        || s[0].last() != Some(&Dim::Static(k))
        || (gamma
            && (!matches!(t[5], DataType::Float16 | DataType::Float32)
                || s[5] != [Dim::Static(k)]
                || t[0] != DataType::Float16))
    {
        return false;
    }
    for (i, w) in [1, 3].into_iter().enumerate() {
        let zp = asymmetric.then(|| s.len() - 2 + i);
        if t[w] != DataType::Uint8
            || t[w + 1] != t[0]
            || zp.is_some_and(|z| t[z] != DataType::Uint8)
            || !projection_shape(k, width, &s[w], &s[w + 1], zp.map(|z| s[z].as_slice()))
        {
            return false;
        }
    }
    true
}

/// The standalone Mul → ReduceSum path switches away from the same
/// 256-lane reduction tree on longer axes. Never specialize unknown lengths.
pub(super) fn valid_l2_axis(shape: &[Dim], axis: i64, round_square: bool) -> bool {
    let rank = shape.len() as i64;
    (-rank..rank).contains(&axis)
        && (!round_square
            || shape[axis.rem_euclid(rank) as usize]
                .as_static()
                .is_some_and(|n| (1..=256).contains(&n)))
}

impl StandaloneCudaRewrite {
    pub(super) fn stamp(node: &mut Node, op: &'static str) {
        node.op_type = op.into();
        node.set_domain(CUDA_DOMAIN);
        node.version = Some(1);
    }

    pub(super) fn stamp_with_epsilon(node: &mut Node, op: &'static str, epsilon: f32) {
        Self::stamp(node, op);
        node.attributes
            .insert("epsilon".into(), Attribute::Float(epsilon));
    }

    pub(crate) fn epsilon(node: &Node) -> Option<f32> {
        node.attr("epsilon")?
            .as_float()
            .filter(|v| v.is_finite() && *v >= 0.)
    }

    fn parse(n: &Node) -> Option<Self> {
        if n.domain() != CUDA_DOMAIN
            || n.has_runtime_artifact()
            || !n.overload.is_empty()
            || n.version.is_some_and(|v| v != 1)
        {
            return None;
        }
        let op = Self::signature(n)?;
        let inputs = n.inputs().len();
        if (op == Self::GateUpQ4 && inputs == 8 && n.inputs()[6..].contains(&None))
            || n.outputs().contains(&None)
            || n.outputs()
                .iter()
                .enumerate()
                .any(|(i, v)| n.inputs().contains(v) || n.outputs()[..i].contains(v))
        {
            return None;
        }
        if op == Self::GatedLinear {
            return gates::valid(n).then_some(op);
        }
        if op == Self::Projection {
            projection::geometry(n)?;
            return Some(op);
        }
        if op == Self::RoundedL2 {
            n.attr("axis")?.as_int()?;
            let square = n.attr("round_square")?.as_int()?;
            if !matches!(square, 0 | 1) {
                return None;
            }
            if let Some(eps) = n.attr("epsilon") {
                // Even a zero-valued Add is an explicit rounding point.
                if square != 1 || !eps.as_float()?.is_finite() {
                    return None;
                }
            }
            return (n.attributes.len() == 2 + usize::from(n.attr("epsilon").is_some()))
                .then_some(op);
        }
        if matches!(op, Self::SiluMul | Self::GateUpQ4) {
            if !matches!(n.attr(ROUND_SIGMOID)?.as_int()?, 0 | 1) {
                return None;
            }
            if op == Self::SiluMul {
                return (n.attributes.len() == 1).then_some(op);
            }
            if !matches!(inputs, 5 | 6 | 8) {
                return None;
            }
            gate_shape(n)?;
            let gamma = n.inputs().get(5).is_some_and(Option::is_some);
            if inputs == 6 && !gamma {
                return None;
            }
            if gamma {
                Self::epsilon(n)?;
            }
            return (n.attributes.len() == 5 + usize::from(gamma)).then_some(op);
        }
        if matches!(op, Self::NarrowRms | Self::SkipRms | Self::ResidualRms) {
            Self::epsilon(n)?;
            (n.attributes.len() == 1).then_some(op)
        } else {
            n.attributes.is_empty().then_some(op)
        }
    }

    pub(crate) fn matches(node: &Node) -> bool {
        Self::parse(node).is_some()
    }

    pub(super) fn protects_uses_of(graph: &Graph, value: ValueId) -> bool {
        graph
            .consumers(value)
            .iter()
            .any(|&consumer| Self::matches(graph.node(consumer)))
    }

    pub(crate) fn validate(node: &Node) -> nxrt_ep_api::Result<()> {
        if node.domain() == CUDA_DOMAIN && !Self::matches(node) {
            return Err(nxrt_ep_api::EpError::KernelFailed(format!(
                "cuda_ep: invalid {}::{} revision, ports or attributes; use the revision 1 native signature",
                node.domain(),
                node.op_type,
            )));
        }
        Ok(())
    }

    // The ordinary registry receives metadata without a Graph. Use the same
    // signature here and on the symbolic graph-kernel path.
    pub(crate) fn accepts(node: &Node, shapes: &[Shape], types: &[DataType]) -> bool {
        Self::parse(node).is_some_and(|op| op.accepts_inputs(node, shapes, types))
    }

    // The narrow store follows X. Gamma is applied in f32 before rounding.
    pub(super) fn narrow_rms(x: &[Dim], scale: &[Dim], tx: DataType, ts: DataType) -> bool {
        matches!(tx, DataType::Float16 | DataType::BFloat16)
            && ts == DataType::Float32
            && matches!(x.last(), Some(Dim::Static(width)) if *width > 0)
            && scale.last() == x.last()
            && scale.len() <= x.len()
            && scale.iter().rev().skip(1).all(|d| *d == Dim::Static(1))
    }

    fn accepts_inputs(self, node: &Node, s: &[Shape], t: &[DataType]) -> bool {
        use DataType::{BFloat16, Float32};
        if !matches!(self, Self::GateUpQ4 | Self::Projection | Self::GatedLinear)
            && (s.len() != node.inputs().len() || t.len() != s.len())
        {
            return false;
        }
        match self {
            Self::RoundedRsqrt | Self::RoundedL2 => {
                matches!(t[0], Float32 | DataType::Float16 | BFloat16)
                    && (self == Self::RoundedRsqrt
                        || valid_l2_axis(
                            &s[0],
                            node.attr("axis")
                                .and_then(Attribute::as_int)
                                .unwrap_or(i64::MAX),
                            node.attr("round_square").and_then(Attribute::as_int) == Some(1),
                        ))
            }
            Self::GatedLinear => gates::outputs(node, s, t).is_some(),
            Self::Projection => projection::accepts(node, s, t),
            Self::GateUpQ4 => gate_inputs(node, s, t),
            Self::SiluMul => {
                s[0] == s[1]
                    && t[0] == t[1]
                    && (DECOMPOSED_SILU_DTYPES.contains(&t[0])
                        || (!round_sigmoid(node) && t[0] == Float32))
            }
            Self::NarrowSilu => DECOMPOSED_SILU_DTYPES.contains(&t[0]),
            Self::HalfWeight => {
                t[0] == Float32
                    && half_weight_matmul::supports_weight_dtype(t[1])
                    && s[1].len() == 2
                    && s[0].last() == s[1].last()
            }
            Self::MatMulBias | Self::GemmRelu => {
                t == [Float32; 3]
                    && crate::kernels::fused_gemm::unsupported_reason(node, s).is_none()
            }
            Self::BiasGelu | Self::FastGelu => {
                t == [Float32; 2]
                    && s[0].len() >= 2
                    && crate::kernels::fused_gelu::last_axis_bias_width(&s[0], &s[1])
                        .is_some_and(|d| d != Dim::Static(0))
            }
            Self::NarrowRms => Self::narrow_rms(&s[0], &s[1], t[0], t[1]),
            Self::ResidualRms | Self::SkipRms => {
                let types_ok = if self == Self::SkipRms {
                    matches!(t, [BFloat16, BFloat16, BFloat16 | Float32])
                } else {
                    t == [Float32; 3]
                };
                types_ok && s[0] == s[1] && s[0].last().is_some_and(|d| s[2] == [*d])
            }
        }
    }

    // Static calls go through ordinary registry dispatch. Validate them
    // before splitting the paths so bad outputs cannot escape via fallback.
    pub(crate) fn needs_sizing(g: &Graph, n: &Node) -> nxrt_ep_api::Result<bool> {
        if !Self::selected(g, n) {
            return Err(nxrt_ep_api::EpError::KernelFailed(format!(
                "cuda_ep: {}::{} node {:?} has incompatible revision, ports, types, shapes or layout; recompile the original ONNX graph for this provider",
                n.domain(),
                n.op_type,
                n.id()
            )));
        }
        Ok(n.output_values()
            .any(|id| g.value(id).shape().iter().any(|dim| !dim.is_static())))
    }

    pub(crate) fn selected(g: &Graph, n: &Node) -> bool {
        g.try_node(n.id()).is_some_and(|live| std::ptr::eq(live, n))
            && select_typed_node(&[NativeKernel(n.id())], g, n, g).is_some()
    }
}

impl nxrt_ir::operator::Operator<'_> for StandaloneCudaRewrite {
    fn decode(g: &Graph, n: &Node) -> Option<Self> {
        if g.opset_import(CUDA_DOMAIN) != Some(1) || g.effective_opset(n) != Some(1) {
            return None;
        }
        Self::candidate(g, n)
    }
}
impl StandaloneCudaRewrite {
    // The rewrite checks the same ports before committing a new import.
    pub(super) fn candidate(g: &Graph, n: &Node) -> Option<Self> {
        let op = Self::parse(n)?;
        let mut shapes = Vec::new();
        let mut types = Vec::new();
        for id in n.input_values() {
            let value = g.try_value(id)?;
            shapes.push(value.tensor_shape()?.clone());
            types.push(value.tensor_dtype()?);
        }
        if op == Self::GatedLinear {
            for (id, (shape, dtype)) in n.output_values().zip(gates::outputs(n, &shapes, &types)?) {
                let output = g.try_value(id)?;
                if output.tensor_dtype() != Some(dtype) || output.tensor_shape() != Some(&shape) {
                    return None;
                }
            }
            return Some(op);
        }
        if !op.accepts_inputs(n, &shapes, &types) {
            return None;
        }
        let mut result = shapes[0].clone();
        match op {
            Self::Projection => *result.last_mut()? = Dim::Static(projection::geometry(n)?.1),
            Self::GateUpQ4 => *result.last_mut()? = Dim::Static(gate_shape(n)?.1),
            Self::HalfWeight => *result.last_mut()? = shapes[1][0],
            Self::MatMulBias | Self::GemmRelu => *result.last_mut()? = shapes[1][1],
            _ => {}
        }
        for (index, id) in n.output_values().enumerate() {
            let output = g.try_value(id)?;
            let stat = op == Self::SkipRms && matches!(index, 1 | 2);
            let shape = if stat {
                &result[..result.len() - 1]
            } else {
                &result[..]
            };
            let dtype = if stat { DataType::Float32 } else { types[0] };
            if output.tensor_dtype() != Some(dtype) || output.tensor_shape()?.as_slice() != shape {
                return None;
            }
        }
        Some(op)
    }
}

// Check both the value metadata and the current owner. Initializers exposed
// as graph inputs are replaceable, including when they have inline defaults.
pub(super) fn packed_owner(g: &Graph, id: ValueId) -> bool {
    let Some(weight) = g.initializer(id) else {
        return false;
    };
    let v = g.value(id);
    g.is_constant_initializer(id)
        && v.producer().is_none()
        && v.tensor_dtype() == Some(weight.dtype())
        && nxrt_ir::as_static_shape(v.shape()).is_some_and(|shape| shape == weight.dims())
        && nxrt_ir::checked_expected_bytes(weight.dtype(), weight.dims())
            .is_some_and(|bytes| !matches!(weight,WeightRef::Inline(t) if t.data.len()!=bytes))
}

struct NativeKernel(NodeId);
impl KernelSpec for NativeKernel {
    type Op<'g> = StandaloneCudaRewrite;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, op: &Self::Op<'_>, g: &Graph) -> bool {
        let n = g.node(self.0);
        *op != StandaloneCudaRewrite::GateUpQ4
            || n.inputs().iter().enumerate().all(|(slot, v)| {
                !matches!(slot, 1..=4 | 6 | 7) || v.is_some_and(|id| packed_owner(g, id))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use DataType::{BFloat16 as BF, Float16 as H, Float32 as F};

    #[test]
    fn native_signatures_select_after_reload_and_reject_invalid_ports() {
        for op in [
            DECOMPOSED_SILU_OP,
            half_weight_matmul::OP,
            "FusedMatMulBias",
            "FusedGemm",
            "SimplifiedLayerNormalization",
            "SkipSimplifiedLayerNormalization",
            FP32_RESIDUAL_RMS_OP,
            "BiasGelu",
            "FastGelu",
        ] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            g.set_opset_import(CUDA_DOMAIN, 1);
            let x = (F, vec![2, 4]);
            let b = (F, vec![4]);
            let (inputs, outputs) = match op {
                DECOMPOSED_SILU_OP => (vec![(H, vec![2, 4])], vec![(H, vec![2, 4])]),
                half_weight_matmul::OP => (vec![x, (BF, vec![5, 4])], vec![(F, vec![2, 5])]),
                "FusedMatMulBias" | "FusedGemm" => (
                    vec![x, (F, vec![4, 5]), (F, vec![5])],
                    vec![(F, vec![2, 5])],
                ),
                "SimplifiedLayerNormalization" => (vec![(H, vec![2, 4]), b], vec![(H, vec![2, 4])]),
                "SkipSimplifiedLayerNormalization" => (
                    vec![(BF, vec![2, 4]), (BF, vec![2, 4]), b],
                    vec![
                        (BF, vec![2, 4]),
                        (F, vec![2]),
                        (F, vec![2]),
                        (BF, vec![2, 4]),
                    ],
                ),
                FP32_RESIDUAL_RMS_OP => (vec![x.clone(), x.clone(), b], vec![x.clone(), x]),
                _ => (vec![x.clone(), b], vec![x]),
            };
            let ins = inputs
                .into_iter()
                .enumerate()
                .map(|(i, (dt, dims))| {
                    let v = g.create_named_value(format!("x{i}"), dt, static_shape(dims));
                    g.add_input(v);
                    Some(v)
                })
                .collect();
            let outs = outputs
                .into_iter()
                .enumerate()
                .map(|(i, (dt, dims))| {
                    let v = g.create_named_value(format!("y{i}"), dt, static_shape(dims));
                    g.add_output(v);
                    v
                })
                .collect();
            let mut node = Node::new(NodeId(0), op, ins, outs);
            if matches!(
                op,
                "SimplifiedLayerNormalization"
                    | "SkipSimplifiedLayerNormalization"
                    | FP32_RESIDUAL_RMS_OP
            ) {
                StandaloneCudaRewrite::stamp_with_epsilon(&mut node, op, 1e-5);
            } else {
                StandaloneCudaRewrite::stamp(&mut node, op);
            }
            g.insert_node(node);
            let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap();
            drop(g);
            let mut loaded = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
            let n = loaded.nodes().values().next().unwrap();
            let id = n.id();
            assert!(
                !StandaloneCudaRewrite::needs_sizing(&loaded, n).unwrap(),
                "{op}"
            );
            let mut stale = loaded.clone();
            let y = stale.outputs()[0];
            stale.value_mut(y).set_shape(static_shape([42]));
            assert!(StandaloneCudaRewrite::needs_sizing(&stale, stale.node(id)).is_err());
            let mut newer = loaded.clone();
            newer.set_opset_import(CUDA_DOMAIN, 2);
            assert!(StandaloneCudaRewrite::needs_sizing(&newer, newer.node(id)).is_err());
            let mut altered = n.clone();
            altered
                .attributes
                .insert("invalid".into(), Attribute::Int(1));
            assert!(StandaloneCudaRewrite::validate(&altered).is_err());
            let mut bad = loaded.clone();
            bad.replace_input(id, 0, None);
            assert!(!StandaloneCudaRewrite::selected(&bad, bad.node(id)));
            let output = loaded.outputs()[0];
            loaded.value_mut(output).set_dtype(DataType::Int32);
            assert!(!StandaloneCudaRewrite::selected(&loaded, loaded.node(id)));
        }
    }
}
