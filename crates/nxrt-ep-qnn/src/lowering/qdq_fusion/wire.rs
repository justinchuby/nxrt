//! QDQ semantics survive ONNX serialization. Each quantized operand contributes
//! (data, scale, zero_point?) and each result contributes (scale, zero_point?).
//! Axis and block size are indexed in the same input-then-output order.
//! Never serialize QAIRT handles, tensor IDs, widened temporaries or packed bias.
use super::*;
use crate::lowering::QdqPath;
use nxrt_ep_api::registry::{KernelSpec, select_typed_node};
use nxrt_ir::operator::Operator;

pub(in crate::lowering) const DOMAIN: &str = "pkg.nxrt._private.qnn";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Add,
    Sub,
    Mul,
    Bias,
    Concat,
    MatMul,
    Weight,
    Reshape,
    Relu,
    Sigmoid,
    Gelu,
    Softmax,
    Transpose,
    Split,
}

impl Kind {
    fn signature(self) -> (&'static str, &'static str, QdqPath) {
        match self {
            Self::Add => ("QdqAdd", "ElementWiseAdd", QdqPath::Binary),
            Self::Sub => ("QdqSub", "ElementWiseSubtract", QdqPath::Binary),
            Self::Mul => ("QdqMul", "ElementWiseMultiply", QdqPath::Binary),
            Self::Bias => ("QdqBias", "ElementWiseAdd", QdqPath::Bias),
            Self::Concat => ("QdqConcat", "Concat", QdqPath::Concat),
            Self::Weight => ("QdqWeightMatMul", "MatMul", QdqPath::MatMul),
            Self::MatMul => ("QdqMatMul", "MatMul", QdqPath::ActivationMatMul),
            Self::Reshape => ("QdqReshape", "Reshape", QdqPath::Reshape),
            Self::Relu => ("QdqRelu", "Relu", QdqPath::Unary),
            Self::Sigmoid => ("QdqSigmoid", "Sigmoid", QdqPath::Unary),
            Self::Gelu => ("QdqGelu", "Gelu", QdqPath::Unary),
            Self::Softmax => ("QdqSoftmax", "Softmax", QdqPath::Unary),
            Self::Transpose => ("QdqTranspose", "Transpose", QdqPath::Unary),
            Self::Split => ("QdqSplit", "Split", QdqPath::Split),
        }
    }
    pub(super) fn arity(self) -> usize {
        if matches!(
            self,
            Self::Add | Self::Sub | Self::Mul | Self::Concat | Self::MatMul | Self::Weight
        ) {
            2
        } else {
            1
        }
    }
}

pub(in crate::lowering) struct Proposal {
    pub path: QdqPath,
    pub call: Node,
    pub unit: LoweredUnit,
}

fn builtin(g: &Graph, n: &Node) -> bool {
    n.is_default_domain()
        && !n.has_runtime_artifact()
        && n.overload.is_empty()
        && !g
            .model_functions
            .contains_key(&ModelFunctionKey::from_node(n))
}

fn integer(n: &Node, key: &str, default: i64) -> Option<i64> {
    n.attr(key).map_or(Some(default), Attribute::as_int)
}

pub(super) struct Source<'a> {
    pub op: &'a Node,
    pub kind: Kind,
    pub dq: &'a [&'a Node],
    pub q: &'a [&'a Node],
    pub transposed: bool,
}

impl Source<'_> {
    pub fn propose(
        self,
        runtime: &QnnRuntime,
        g: &Graph,
        resolver: Option<&dyn InitializerResolver>,
        consumed: Vec<NodeId>,
    ) -> Option<Proposal> {
        let Self {
            op,
            kind,
            dq,
            q,
            transposed,
        } = self;
        if !builtin(g, op)
            || dq.len() != kind.arity()
            || q.is_empty()
            || op
                .input_values()
                .chain(op.output_values())
                .any(|id| g.value(id).tensor_shape().is_none())
            || !op.attributes.keys().all(|key| match kind {
                Kind::Split => matches!(key.as_str(), "axis" | "num_outputs"),
                Kind::Softmax | Kind::Concat => key == "axis",
                Kind::Transpose => key == "perm",
                Kind::Reshape => key == "allowzero",
                Kind::Gelu => key == "approximate",
                _ => false,
            })
        {
            return None;
        }
        let mut ports = Vec::new();
        let mut outputs = Vec::new();
        let mut axes = Vec::new();
        let mut blocks = Vec::new();
        for (i, n) in dq.iter().chain(q).enumerate() {
            if !builtin(g, n)
                || !(2..=3).contains(&n.inputs().len())
                || n.outputs().len() != 1
                || n.op_type
                    != if i < dq.len() {
                        "DequantizeLinear"
                    } else {
                        "QuantizeLinear"
                    }
                || !n.attributes.iter().all(|(key, v)| match (key.as_str(), v) {
                    ("axis" | "block_size" | "output_dtype", Attribute::Int(_)) => true,
                    ("precision", Attribute::Int(0)) | ("saturate", Attribute::Int(1)) => {
                        i >= dq.len()
                    }
                    _ => false,
                })
            {
                return None;
            }
            let data = n.inputs()[0]?;
            let result = n.outputs()[0]?;
            if g.value(data).tensor_shape() != g.value(result).tensor_shape()
                || q16::attribute_dtype(n, "output_dtype")
                    .ok()?
                    .is_some_and(|dt| dt != g.value(result).dtype())
            {
                return None;
            }
            if i < dq.len() {
                ports.push(Some(data));
            } else {
                outputs.push(result);
            }
            ports.push(Some(n.inputs()[1]?));
            ports.push(n.inputs().get(2).copied().flatten());
            axes.push(integer(n, "axis", 1)?);
            blocks.push(integer(n, "block_size", 0)?);
        }
        if matches!(kind, Kind::Bias | Kind::Reshape) {
            ports.push(Some(op.inputs().get(1).copied().flatten()?));
        }
        let mut call = Node::new(op.id(), kind.signature().0, ports, outputs);
        call.version = Some(1);
        call.set_domain(DOMAIN);
        let attrs = &mut call.attributes;
        attrs.insert("axes".into(), Attribute::Ints(axes));
        attrs.insert("blocks".into(), Attribute::Ints(blocks));
        match kind {
            Kind::MatMul => {
                attrs.insert("transB".into(), Attribute::Int(i64::from(transposed)));
            }
            Kind::Softmax | Kind::Concat | Kind::Split => {
                let axis = integer(op, "axis", if kind == Kind::Softmax { -1 } else { 0 })?;
                attrs.insert("axis".into(), Attribute::Int(axis));
                if kind == Kind::Split {
                    let rank = g.value(dq[0].inputs()[0]?).rank()?;
                    let dim = normalize_axis(axis, rank, &op.name).ok()? as usize;
                    let sizes = q
                        .iter()
                        .map(|n| {
                            Some(i64::from(
                                *require_static_dims(runtime.backend(), g, n.outputs()[0]?)
                                    .ok()?
                                    .get(dim)?,
                            ))
                        })
                        .collect::<Option<Vec<_>>>()?;
                    if let Some(id) = op.inputs().get(1).copied().flatten() {
                        if op.attr("num_outputs").is_some()
                            || literal_shape(g, id, resolver)? != sizes
                        {
                            return None;
                        }
                    } else {
                        let width = *require_static_dims(runtime.backend(), g, dq[0].inputs()[0]?)
                            .ok()?
                            .get(dim)?;
                        let count = u32::try_from(q.len()).ok()?;
                        if count == 0
                            || integer(op, "num_outputs", i64::from(count))? != i64::from(count)
                            || sizes[..sizes.len() - 1]
                                .iter()
                                .any(|&v| v != i64::from(width.div_ceil(count)))
                        {
                            return None;
                        }
                    }
                    attrs.insert("sizes".into(), Attribute::Ints(sizes));
                }
            }
            Kind::Transpose => {
                let rank = g.value(dq[0].inputs()[0]?).rank()?;
                let perm = match op.attr("perm") {
                    Some(a) => a.as_ints()?.to_vec(),
                    None => (0..rank as i64).rev().collect(),
                };
                attrs.insert("perm".into(), Attribute::Ints(perm));
            }
            Kind::Reshape => {
                attrs.insert(
                    "allowzero".into(),
                    Attribute::Int(integer(op, "allowzero", 0)?),
                );
            }
            Kind::Gelu
                if op
                    .attr("approximate")
                    .is_some_and(|a| !matches!(a,Attribute::String(v) if v==b"none")) =>
            {
                return None;
            }
            _ => {}
        }
        let mut unit = lower(runtime, g, &call, resolver)?;
        unit.consumed_nodes = consumed;
        validate_lowered_unit(runtime, g, resolver, &unit).ok()?;
        Some(Proposal {
            path: kind.signature().2,
            call,
            unit,
        })
    }
}

fn literal_shape(g: &Graph, id: ValueId, r: Option<&dyn InitializerResolver>) -> Option<Vec<i64>> {
    let v = g.try_value(id)?;
    let data = crate::lowering::read_const_i64_vec(g, id, r)?;
    (v.dtype() == DataType::Int64
        && as_static_shape(v.shape())? == [data.len()]
        && read_initializer_bytes(g, id, r)?.len() == data.len().checked_mul(8)?)
    .then_some(data)
}

struct Call<'g> {
    kind: Kind,
    node: &'g Node,
    axes: &'g [i64],
    blocks: &'g [i64],
}
impl<'g> Operator<'g> for Call<'g> {
    fn decode(g: &'g Graph, n: &'g Node) -> Option<Self> {
        use Kind::*;
        if n.domain() != DOMAIN
            || g.effective_opset(n) != Some(1)
            || n.version.is_some_and(|v| v != 1)
            || n.has_runtime_artifact()
            || !n.overload.is_empty()
            || g.model_functions
                .contains_key(&ModelFunctionKey::from_node(n))
        {
            return None;
        }
        let kind = [
            Add, Sub, Mul, Bias, Concat, MatMul, Reshape, Relu, Sigmoid, Gelu, Softmax, Transpose,
            Split, Weight,
        ]
        .into_iter()
        .find(|k| k.signature().0 == n.op_type)?;
        let keys: &[&str] = match kind {
            Softmax | Concat => &["axis"],
            Split => &["axis", "sizes"],
            Transpose => &["perm"],
            Weight => &["transB", "compute"],
            MatMul => &["transB"],
            Reshape => &["allowzero"],
            _ => &[],
        };
        let axes = n.attr("axes")?.as_ints()?;
        let blocks = n.attr("blocks")?.as_ints()?;
        let count = n.outputs().len();
        if count == 0
            || (kind != Split && count != 1)
            || n.output_values().count() != count
            || n.attributes.len() != keys.len() + 2
            || keys.iter().any(|k| n.attr(k).is_none())
            || axes.len() != kind.arity() + count
            || blocks.len() != axes.len()
            || n.inputs().len()
                != kind.arity() * 3 + count * 2 + usize::from(matches!(kind, Bias | Reshape))
        {
            return None;
        }
        Some(Self {
            kind,
            node: n,
            axes,
            blocks,
        })
    }
}

struct Dispatch;
impl KernelSpec for Dispatch {
    type Op<'g> = Call<'g>;
    type Context = Graph;
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
        &[nxrt_ir::LayoutConstraint::Contiguous];
    fn admits(&self, call: &Call<'_>, g: &Graph) -> bool {
        call.node
            .input_values()
            .chain(call.node.output_values())
            .all(|id| {
                g.value(id)
                    .tensor_shape()
                    .is_some_and(|s| s.iter().all(|d| d.is_static()))
            })
    }
}

pub(in crate::lowering) fn admitted(g: &Graph, n: &Node) -> bool {
    select_typed_node(&[Dispatch], g, n, g).is_some()
}

fn exact_storage(
    g: &Graph,
    id: ValueId,
    r: Option<&dyn InitializerResolver>,
) -> Option<Vec<usize>> {
    let v = g.try_value(id)?;
    let shape = as_static_shape(v.tensor_shape()?)?;
    let count = shape.iter().try_fold(1usize, |p, &x| p.checked_mul(x))?;
    (v.dtype().checked_storage_bytes(count)? == read_initializer_bytes(g, id, r)?.len())
        .then_some(shape)
}

impl Call<'_> {
    fn tensor(
        &self,
        backend: QnnBackendKind,
        g: &Graph,
        r: Option<&dyn InitializerResolver>,
        i: usize,
    ) -> Option<LoweredTensor> {
        let n = self.node;
        let arity = self.kind.arity();
        let (id, base) = if i < arity {
            (n.inputs()[3 * i]?, 3 * i + 1)
        } else {
            (n.outputs()[i - arity]?, arity + 2 * i)
        };
        let scale = n.inputs()[base]?;
        let zp = n.inputs()[base + 1];
        let dims = require_static_dims(backend, g, id).ok()?;
        let shape = exact_storage(g, scale, r)?;
        if let Some(z) = zp
            && (g.value(z).dtype() != g.value(id).dtype() || exact_storage(g, z, r)? != shape)
        {
            return None;
        }
        let block = u32::try_from(self.blocks[i]).ok()?;
        let axis = self.axes[i];
        if block != 0 || !shape.is_empty() {
            let a = normalize_axis(axis, dims.len(), &n.name).ok()? as usize;
            if block > 0 {
                let mut expected = dims.clone();
                expected[a] = expected[a].div_ceil(block);
                if shape
                    .iter()
                    .copied()
                    .ne(expected.iter().map(|&d| d as usize))
                {
                    return None;
                }
            } else if shape != [dims[a] as usize] {
                return None;
            }
        }
        let spec = EncodingInputs {
            scale: Some(scale),
            zero: zp,
            axis,
            block: i64::from(block),
        };
        let (data_type, quant) = decode_encoding(backend, g, n, id, r, spec).ok()?;
        Some(LoweredTensor::OnnxValue {
            value_id: id,
            data_type,
            dims,
            quant,
        })
    }
}

fn matmul(a: &[usize], b: &[usize], transpose: bool) -> Option<Vec<usize>> {
    if a.is_empty() || b.is_empty() || (transpose && b.len() != 2) {
        return None;
    }
    let mut shape = nxrt_ir::broadcast_shapes(
        &a[..a.len().saturating_sub(2)],
        &b[..b.len().saturating_sub(2)],
    )
    .ok()?;
    let k = b.len() - if transpose || b.len() == 1 { 1 } else { 2 };
    if a.last()? != &b[k] {
        return None;
    }
    if a.len() > 1 {
        shape.push(a[a.len() - 2]);
    }
    if b.len() > 1 {
        shape.push(b[b.len() - if transpose { 2 } else { 1 }]);
    }
    Some(shape)
}

pub(in crate::lowering) fn lower(
    runtime: &QnnRuntime,
    g: &Graph,
    n: &Node,
    r: Option<&dyn InitializerResolver>,
) -> Option<LoweredUnit> {
    use Kind::*;
    let call = select_typed_node(&[Dispatch], g, n, g)?.op;
    let backend = runtime.backend();
    let arity = call.kind.arity();
    if matches!(call.kind, Weight) {
        return weight::replay(&call, runtime, g, r);
    }
    let tensors = (0..call.axes.len())
        .map(|i| call.tensor(backend, g, r, i))
        .collect::<Option<Vec<_>>>()?;
    let mut inputs = tensors;
    let outputs = inputs.split_off(arity);
    let shape = |t: &LoweredTensor| t.dims().iter().map(|&d| d as usize).collect::<Vec<_>>();
    let x = shape(&inputs[0]);
    let y = shape(&outputs[0]);
    let mut params = Vec::new();
    let mut ops = Vec::new();
    let id = n.id().0;
    let axis = || normalize_axis(n.attr("axis")?.as_int()?, x.len(), &n.name).ok();
    let flag = |key: &str| match n.attr(key)?.as_int()? {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    let expected = match call.kind {
        Weight => return None,
        MatMul => {
            let transpose = flag("transB")?;
            let dims = matmul(&x, &shape(&inputs[1]), transpose)?;
            params.push(QnnParamSpec::ScalarBool {
                name: "transpose_in0",
                value: false,
            });
            params.push(QnnParamSpec::ScalarBool {
                name: "transpose_in1",
                value: transpose,
            });
            dims
        }
        Bias => {
            let vid = n.inputs().last().copied().flatten()?;
            let b = exact_storage(g, vid, r)?;
            let vals = read_const_f32_vec(g, vid, r)?;
            if vals.iter().any(|v| !v.is_finite()) {
                return None;
            }
            let (bytes, quant) = quantize_static_f32_to_u16(&vals);
            if !matches!(quant,QuantEncoding::ScaleOffset{scale,..} if scale.is_normal()) {
                return None;
            }
            inputs.push(LoweredTensor::StaticConstant {
                name: format!("qnn_{id}_bias_u16"),
                data_type: crate::ffi::QNN_DATATYPE_UFIXED_POINT_16,
                dims: require_static_dims(backend, g, vid).ok()?,
                quant,
                bytes,
            });
            nxrt_ir::broadcast_shapes(&x, &b).ok()?
        }
        Add | Sub | Mul => {
            let dims = nxrt_ir::broadcast_shapes(&x, &shape(&inputs[1])).ok()?;
            widen(&mut inputs, &outputs[0], id, &mut ops);
            dims
        }
        Reshape => {
            let target = literal_shape(g, n.inputs().last().copied().flatten()?, r)?;
            nxrt_ir::shape_transform::reshape(&x, &target, flag("allowzero")?).ok()?
        }
        Softmax | Split | Concat => {
            let a = axis()?;
            params.push(QnnParamSpec::ScalarU32 {
                name: "axis",
                value: a,
            });
            let a = a as usize;
            if call.kind == Concat {
                let mut b = shape(&inputs[1]);
                let size = *b.get(a)?;
                b[a] = x[a];
                if b != x {
                    return None;
                }
                b[a] = b[a].checked_add(size)?;
                b
            } else if call.kind == Split {
                let sizes = n.attr("sizes")?.as_ints()?;
                if sizes.len() != outputs.len() {
                    return None;
                }
                let mut total = 0u32;
                let mut values = Vec::new();
                for (&size, out) in sizes.iter().zip(&outputs) {
                    let size = u32::try_from(size).ok()?;
                    let mut expected = x.clone();
                    expected[a] = size as usize;
                    if expected != shape(out) {
                        return None;
                    }
                    total = total.checked_add(size)?;
                    values.push(total);
                }
                if total as usize != x[a] {
                    return None;
                }
                values.pop();
                params.push(QnnParamSpec::TensorU32 {
                    name: "split_index",
                    dims: vec![u32::try_from(values.len()).ok()?],
                    values,
                });
                y.clone()
            } else {
                params.push(QnnParamSpec::ScalarF32 {
                    name: "beta",
                    value: 1.,
                });
                x
            }
        }
        Transpose => {
            let perm = n.attr("perm")?.as_ints()?;
            let mut seen = vec![false; x.len()];
            if perm.len() != x.len() {
                return None;
            }
            let mut dims = Vec::new();
            for &idx in perm {
                let i = usize::try_from(idx).ok()?;
                if std::mem::replace(seen.get_mut(i)?, true) {
                    return None;
                }
                dims.push(x[i]);
            }
            params.push(QnnParamSpec::TensorU32 {
                name: "perm",
                dims: vec![x.len() as u32],
                values: perm.iter().map(|&v| v as u32).collect(),
            });
            dims
        }
        Gelu | Sigmoid | Relu => x,
    };
    if expected != y {
        return None;
    }
    let (_, qnn_op_type, _) = call.kind.signature();
    ops.push(LoweredQnnOp {
        name: format!("qnn_{id}_Qdq_{qnn_op_type}"),
        qnn_op_type,
        params,
        inputs,
        outputs,
    });
    Some(LoweredUnit {
        consumed_nodes: vec![n.id()],
        ops,
    })
}

// The shader choice and exact fixed-point widening are deliberately not wire attributes.
fn widen(inputs: &mut [LoweredTensor], out: &LoweredTensor, id: u32, ops: &mut Vec<LoweredQnnOp>) {
    use crate::ffi::{QNN_DATATYPE_UFIXED_POINT_8 as U8, QNN_DATATYPE_UFIXED_POINT_16 as U16};
    let index = match (
        inputs[0].data_type(),
        inputs[1].data_type(),
        out.data_type(),
    ) {
        (U8, U16, U16) => 0,
        (U16, U8, U16) => 1,
        _ => return,
    };
    let x = &mut inputs[index];
    let quant = match *x.quant() {
        QuantEncoding::ScaleOffset { scale, offset }
            if (scale / 256.).is_normal() && offset.checked_mul(256).is_some() =>
        {
            QuantEncoding::ScaleOffset {
                scale: scale / 256.,
                offset: offset * 256,
            }
        }
        _ => x.quant().clone(),
    };
    let wide = LoweredTensor::Internal {
        name: format!("qnn_{id}_cvt_{index}_u16"),
        data_type: U16,
        dims: x.dims().to_vec(),
        quant,
    };
    ops.push(LoweredQnnOp {
        name: format!("qnn_{id}_Qdq_Convert{index}"),
        qnn_op_type: "Convert",
        params: vec![],
        inputs: vec![std::mem::replace(x, wide.clone())],
        outputs: vec![wide],
    });
}

pub(in crate::lowering) mod weight;
