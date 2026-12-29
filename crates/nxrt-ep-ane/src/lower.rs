use super::{DataType, Graph, Node, Result, error};
use ane::{DataType::Float16, Graph as Builder, Tensor};
use nxrt_ir::{ValueId, WeightRef, as_static_shape};
use std::collections::HashMap;

mod group_normalization;
pub(super) use group_normalization::lower as group_norm;
mod transformer;
pub(super) use transformer::{Activation, Mask, attention, query_tile, tiled_attention};
mod tree;
pub(super) use tree::needs_nan_restore;

// MIL stores normalization epsilon in FP16. Never silently remove the
// variance floor from constant rows. Keep the source value for rescaling.
pub(super) fn norm_epsilon(n: &Node) -> Result<f32> {
    let kind = &n.op_type;
    let eps = n
        .attr("epsilon")
        .map_or(Some(1e-5), |a| a.as_float())
        .ok_or_else(|| error(format!("{kind} epsilon must be FLOAT")))?;
    let half = half::f16::from_f32(eps);
    if kind == "GroupNormalization" && eps == 0. {
        return Ok(eps);
    }
    if !half.is_finite() || half <= half::f16::ZERO {
        return Err(error(format!(
            "{kind} epsilon {eps} must round to a positive finite Float16 on ANE"
        )));
    }
    Ok(eps)
}

pub(super) fn lossy_epsilon(epsilon: f32) -> bool {
    (half::f16::from_f32(epsilon).to_f32() - epsilon).abs() > epsilon / 1024.
}

pub(super) struct Plan {
    pub graph: Builder,
    pub inputs: HashMap<Tensor, (usize, Option<super::specialize::Transform>)>,
    pub outputs: Vec<Tensor>,
    pub output_shapes: Vec<Vec<usize>>,
}

fn shape(g: &Graph, id: ValueId) -> Result<Vec<usize>> {
    let v = g.value(id);
    let dims = v.tensor_shape().and_then(|s| as_static_shape(s)).ok_or_else(|| error(format!(
        "value {id:?} requires a static nonempty shape, got {:?}; run shape inference before ANE admission", v.tensor_shape()
    )))?;
    let valid_shape = (1..=4).contains(&dims.len())
        && dims.iter().all(|&d| d > 0 && d <= i32::MAX as usize)
        && dims
            .iter()
            .try_fold(2usize, |n, d| n.checked_mul(*d))
            .is_some_and(|bytes| bytes <= isize::MAX as usize);
    if v.tensor_dtype() != Some(DataType::Float16) || !valid_shape {
        return Err(error(format!(
            "value {id:?} requires static nonempty FP16 rank 1..4, got {:?} {:?}",
            v.tensor_dtype(),
            v.tensor_shape()
        )));
    }
    Ok(dims)
}

pub(super) fn source(b: &Builder, dims: &[usize], bytes: Option<&[u8]>) -> Result<Tensor> {
    shared_source(b, dims, bytes)
}

pub(super) fn shared_source(
    b: &Builder,
    dims: &[usize],
    bytes: Option<impl Into<std::sync::Arc<[u8]>>>,
) -> Result<Tensor> {
    let build = |e| error(format!("creating FP16 tensor {dims:?}: {e}"));
    fn make<const N: usize>(
        b: &Builder,
        dims: [usize; N],
        bytes: Option<impl Into<std::sync::Arc<[u8]>>>,
    ) -> std::result::Result<Tensor, ane::GraphError> {
        match bytes {
            Some(data) => b.constant_with_shared_bytes(data, dims, Float16),
            None => b.placeholder(dims, Float16),
        }
    }
    match *dims {
        [a] => make(b, [a], bytes),
        [a, c] => make(b, [a, c], bytes),
        [a, c, d] => make(b, [a, c, d], bytes),
        [a, c, d, e] => make(b, [a, c, d, e], bytes),
        _ => return Err(error(format!("unsupported shape {dims:?}; use rank 1..4"))),
    }
    .map_err(build)
}

fn gather_repeats(g: &Graph, node: &Node, version: u64) -> Result<usize> {
    let invalid = || {
        error(
            "ANE Gather requires a rank-one FP16 source and immutable Int64 indices repeating every source item equally in order on axis 0",
        )
    };
    if !(13..=29).contains(&version)
        || !node.overload.is_empty()
        || node.attributes.keys().any(|key| key != "axis")
        || node
            .attr("axis")
            .is_some_and(|axis| !matches!(axis.as_int(), Some(0 | -1)))
    {
        return Err(invalid());
    }
    let [Some(data), Some(indices)] = node.inputs() else {
        return Err(invalid());
    };
    let dims = shape(g, *data)?;
    let &[extent] = dims.as_slice() else {
        return Err(invalid());
    };
    if !g.is_constant_initializer(*indices) {
        return Err(invalid());
    }
    let Some(WeightRef::Inline(table)) = g.initializer(*indices) else {
        return Err(error(
            "resolve the ANE Gather index initializer to inline bytes before compiling",
        ));
    };
    let &[count] = table.dims.as_slice() else {
        return Err(invalid());
    };
    let indices = g.value(*indices);
    if table.dtype != DataType::Int64
        || indices.tensor_dtype() != Some(DataType::Int64)
        || !matches!(indices.tensor_shape().map(Vec::as_slice), Some([n]) if n.as_static() == Some(count))
        || table.checked_expected_bytes() != Some(table.data.len())
        || count == 0
        || count > i32::MAX as usize
        || !count.is_multiple_of(extent)
    {
        return Err(invalid());
    }
    let repeats = count / extent;
    for (i, bytes) in table.data.chunks_exact(8).enumerate() {
        let raw = i64::from_le_bytes(bytes.try_into().expect("checked Gather index element size"));
        let index = nxrt_ep_ops::gather::normalize_index(raw, extent)?;
        if index != i / repeats {
            return Err(invalid());
        }
    }
    Ok(repeats)
}

/// Pack private OHWI views directly as OIHW (Conv) or IOHW (ConvTranspose).
pub(super) fn filter_source(g: &Graph, view: ValueId) -> Option<(ValueId, bool)> {
    let uses = g.uses(view);
    let [(id, 1)] = uses.as_slice() else {
        return None;
    };
    let conv = g.node(*id);
    let (_, source) = nxrt_ir::conv::channels_last_filter(g, conv)?;
    g.is_constant_initializer(source)
        .then_some((source, conv.op_type == "ConvTranspose"))
}

pub(super) fn filter_indices(
    [outer, inner, h, w]: [usize; 4],
    transposed: bool,
) -> impl Iterator<Item = usize> {
    let taps = h * w;
    (0..outer).flat_map(move |a| {
        (0..inner).flat_map(move |b| {
            let (o, i, channels) = if transposed {
                (b, a, outer)
            } else {
                (a, b, inner)
            };
            (0..taps).map(move |tap| (o * taps + tap) * channels + i)
        })
    })
}

pub(super) fn static_convolution(g: &Graph, n: &Node) -> bool {
    static_convolution_with(g, n, |id| g.is_constant_initializer(id))
}

pub(super) fn static_convolution_with(
    g: &Graph,
    n: &Node,
    immutable: impl Fn(ValueId) -> bool,
) -> bool {
    let [Some(x), Some(w), rest @ ..] = n.inputs() else {
        return false;
    };
    let rank = |id| g.value(id).tensor_shape().map(Vec::len);
    rank(*x) == rank(*w)
        && (immutable(*w) || filter_source(g, *w).is_some())
        && rest.iter().all(|v| v.is_some_and(&immutable))
}

// A reshape of the weight in MIL would lose its compile-time constant status.
// Insert the singleton height while binding a private NCW filter instead.
pub(super) fn constant_shape(g: &Graph, id: ValueId, mut dims: Vec<usize>) -> Vec<usize> {
    if dims.len() == 3
        && !g.value(id).is_graph_output()
        && g.uses(id).iter().all(|&(node, slot)| {
            slot == 1 && matches!(g.node(node).op_type.as_str(), "Conv" | "ConvTranspose")
        })
    {
        dims.insert(2, 1);
    }
    dims
}

// Capability checks run the same shape and operator checks, without copying weights.
pub(super) fn plan(g: &Graph, materialize: bool) -> Result<Plan> {
    if g.outputs().is_empty() {
        return Err(error("provide at least one FP16 graph output"));
    };
    let b = Builder::new();
    let mut tensors = HashMap::new();
    let boundary: HashMap<_, _> = g
        .inputs()
        .iter()
        .copied()
        .enumerate()
        .map(|(slot, id)| (id, slot))
        .collect();
    let mut inputs = HashMap::new();
    for id in g
        .topological_order()
        .map_err(|e| error(format!("invalid graph order: {e}")))?
    {
        let node = g.node(id);
        let &[Some(out)] = node.outputs() else {
            return Err(error(format!("node {id:?} requires one output")));
        };
        if needs_nan_restore(node) && !g.uses(out).is_empty() {
            return Err(error(
                "TreeEnsemble SOFTMAX_ZERO needs a terminal output for NaN restoration",
            ));
        }
        let version = g.effective_opset(node).unwrap_or(0);
        if node.op_type == "Transpose"
            && (7..=29).contains(&version)
            && let Some((raw, transposed)) = filter_source(g, out)
        {
            let dims: [usize; 4] = shape(g, out)?
                .try_into()
                .map_err(|_| error("expected OIHW filter"))?;
            let Some(WeightRef::Inline(w)) = g.initializer(raw) else {
                return Err(error(format!(
                    "resolve OHWI filter {raw:?} to inline FP16 bytes before ANE compilation"
                )));
            };
            if w.dtype != DataType::Float16
                || w.dims != shape(g, raw)?
                || w.checked_expected_bytes() != Some(w.data.len())
            {
                return Err(error(format!(
                    "expected FP16 OHWI storage for filter {raw:?}"
                )));
            }
            let packed = materialize.then(|| {
                let mut bytes = Vec::with_capacity(w.data.len());
                for i in filter_indices(dims, transposed) {
                    bytes.extend_from_slice(&w.data[i * 2..i * 2 + 2]);
                }
                bytes
            });
            tensors.insert(out, source(&b, &dims, packed.as_deref())?);
            continue;
        }
        let repeats = if node.is_default_domain() && node.op_type == "Gather" {
            Some(gather_repeats(g, node, version)?)
        } else {
            None
        };
        let mut args = Vec::new();
        if matches!(node.op_type.as_str(), "Conv" | "ConvTranspose") && !static_convolution(g, node)
        {
            return Err(error(format!(
                "{} at {id:?} requires immutable filters matching input rank and optional constant bias",
                node.op_type
            )));
        }
        for (index, slot) in node.inputs().iter().enumerate() {
            if repeats.is_some() && index == 1 {
                continue;
            }
            let Some(value) = *slot else {
                return Err(error(format!("missing operand of {id:?}")));
            };
            let tensor = if let Some(&t) = tensors.get(&value) {
                t
            } else {
                let dims = shape(g, value)?;
                let t = if g.is_constant_initializer(value) {
                    let Some(WeightRef::Inline(w)) = g.initializer(value) else {
                        return Err(error(format!(
                            "resolve initializer {value:?} to inline FP16 bytes before ANE compilation"
                        )));
                    };
                    if w.dtype != DataType::Float16
                        || w.dims != dims
                        || w.checked_expected_bytes() != Some(w.data.len())
                    {
                        return Err(error(format!(
                            "invalid initializer {value:?}; expected FP16 {dims:?}"
                        )));
                    }
                    source(
                        &b,
                        &constant_shape(g, value, dims),
                        materialize.then_some(&w.data[..]),
                    )?
                } else {
                    let &i = boundary
                        .get(&value)
                        .ok_or_else(|| error(format!("unbound input {value:?} at {id:?}")))?;
                    let t = source(&b, &dims, None)?;
                    inputs.insert(t, (i, None));
                    t
                };
                tensors.insert(value, t);
                t
            };
            args.push(tensor);
        }
        let result = if let Some(repeats) = repeats {
            let source = &args[0];
            let width = source.shape()[0];
            if repeats == 1 {
                Ok(*source)
            } else {
                b.reshape(source, [width, 1])
                    .and_then(|v| b.tile(&v, &[1, repeats]))
                    .and_then(|v| b.reshape(&v, [width * repeats]))
                    .map_err(error)
            }
        } else {
            op(&b, node, version, &args, materialize)
        }
        .map_err(|e| {
            error(format!(
                "node {id:?} {}::{} opset {version}: {e}",
                node.domain(),
                node.op_type
            ))
        })?;
        let expected = shape(g, out)?;
        if result.shape() != expected {
            return Err(error(format!(
                "node {id:?} inferred {:?}, graph declares {expected:?}; check shape inference",
                result.shape()
            )));
        }
        tensors.insert(out, result);
    }
    if inputs.is_empty() {
        return Err(error(
            "provide a graph with a runtime input and a computed output",
        ));
    }
    let outputs = g
        .outputs()
        .iter()
        .map(|target| {
            if g.value(*target).producer().is_none() {
                return Err(error("ANE requires computed outputs"));
            }
            tensors
                .get(target)
                .copied()
                .ok_or_else(|| error("graph output has no ANE binding"))
        })
        .collect::<Result<_>>()?;
    Ok(Plan {
        graph: b,
        output_shapes: g
            .outputs()
            .iter()
            .map(|&id| shape(g, id))
            .collect::<Result<_>>()?,
        inputs,
        outputs,
    })
}

fn spatial_padding(n: &Node, args: &[Tensor], mode: &str) -> Result<Node> {
    let invalid = || {
        error(format!(
            "{} {mode} requires NCHW, no explicit pads and positive 2D window parameters",
            n.op_type
        ))
    };
    if n.attr("pads").is_some() {
        return Err(invalid());
    }
    let [_, _, h, w] = args.first().ok_or_else(invalid)?.shape()[..] else {
        return Err(invalid());
    };
    let pair = |key, default| -> Result<[usize; 2]> {
        let Some(a) = n.attr(key) else {
            return Ok(default);
        };
        let Some(&[y, x]) = a.as_ints() else {
            return Err(invalid());
        };
        if !(1..=i32::MAX as i64).contains(&y) || !(1..=i32::MAX as i64).contains(&x) {
            return Err(invalid());
        }
        Ok([y as usize, x as usize])
    };
    let kernel = if n.op_type == "Conv" {
        let [_, _, kh, kw] = args.get(1).ok_or_else(invalid)?.shape()[..] else {
            return Err(invalid());
        };
        [kh, kw]
    } else {
        pair("kernel_shape", [0; 2])?
    };
    let stride = pair("strides", [1; 2])?;
    let dilation = pair("dilations", [1; 2])?;
    let mut pads = vec![0i64; 4];
    if kernel.contains(&0) {
        return Err(invalid());
    }
    if mode != "VALID" {
        for (i, extent) in [h, w].into_iter().enumerate() {
            let span = (kernel[i] - 1) * dilation[i] + 1;
            let total = span.saturating_sub(1 + (extent - 1) % stride[i]);
            let first = if mode == "SAME_LOWER" {
                total.div_ceil(2)
            } else {
                total / 2
            };
            pads[i] = first as i64;
            pads[i + 2] = (total - first) as i64;
        }
    }
    let mut explicit = n.clone();
    explicit.attributes.remove("auto_pad");
    explicit
        .attributes
        .insert("pads".into(), nxrt_ir::Attribute::Ints(pads));
    Ok(explicit)
}

pub(super) fn convolution_descriptor(
    n: &Node,
    temporal: bool,
    weight: [usize; 4],
) -> Result<ane::Convolution2dDescriptor> {
    let invalid = || {
        error(format!(
            "invalid {} attributes for filter {weight:?}; use explicit padding, positive strides and dilations and matching kernel shape",
            n.op_type
        ))
    };
    let mut d = ane::Convolution2dDescriptor::default();
    let extent = |v: i64| {
        i32::try_from(v)
            .ok()
            .filter(|&v| v >= 0)
            .map(|v| v as usize)
            .ok_or_else(invalid)
    };
    for (key, a) in &n.attributes {
        match (key.as_str(), a.as_ints()) {
            ("kernel_shape", Some([l])) if temporal && extent(*l)? == weight[3] => {}
            ("strides", Some([l])) if temporal => d.strides[1] = extent(*l)?,
            ("dilations", Some([l])) if temporal => d.dilations[1] = extent(*l)?,
            ("pads", Some([l, r])) if temporal => d.padding = [0, 0, extent(*l)?, extent(*r)?],
            ("kernel_shape", Some([h, l]))
                if !temporal && [extent(*h)?, extent(*l)?] == weight[2..] => {}
            ("strides", Some([h, l])) if !temporal => d.strides = [extent(*h)?, extent(*l)?],
            ("dilations", Some([h, l])) if !temporal => d.dilations = [extent(*h)?, extent(*l)?],
            ("pads", Some([t, l, u, r])) if !temporal => {
                d.padding = [extent(*t)?, extent(*u)?, extent(*l)?, extent(*r)?]
            }
            ("group", _) => d.groups = extent(a.as_int().ok_or_else(invalid)?)?,
            ("auto_pad", _) if a.as_str() == Some("NOTSET") => {}
            _ => return Err(invalid()),
        }
    }
    Ok(d)
}

fn convolution(
    b: &Builder,
    n: &Node,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    materialize: bool,
) -> Result<Tensor> {
    let invalid = || {
        error(format!(
            "{} requires NCW or NCHW, a matching constant filter, explicit spatial padding, positive strides, dilations and group, and optional channel bias",
            n.op_type
        ))
    };
    let transposed = n.op_type == "ConvTranspose";
    let temporal = x.shape().len() == 3;
    let input = match *x.shape() {
        [batch, c, width] => [batch, c, 1, width],
        [batch, c, h, width] => [batch, c, h, width],
        _ => return Err(invalid()),
    };
    let weight: [usize; 4] = w.shape().try_into().map_err(|_| invalid())?;
    if temporal && weight[2] != 1 {
        return Err(invalid());
    }
    let d = convolution_descriptor(n, temporal, weight)?;
    if transposed && d.strides.iter().any(|&s| s > 2) {
        return Err(error(
            "native ANE ConvTranspose can miscompute large strides; use width phase lowering or another provider",
        ));
    }
    let transpose = ane::ConvolutionTranspose2dDescriptor {
        groups: d.groups,
        padding: d.padding,
        strides: d.strides,
        dilations: d.dilations,
        ..Default::default()
    };
    let out = if transposed {
        transpose.output_shape(input, weight)
    } else {
        d.output_shape(input, weight)
    }
    .map_err(error)?;
    if bias.is_some_and(|v| v.shape() != [out[1]]) || (temporal && out[2] != 1) {
        return Err(invalid());
    }
    let expanded;
    let x = if temporal {
        expanded = b.reshape(x, input).map_err(error)?;
        &expanded
    } else {
        x
    };
    let y = if !materialize {
        b.placeholder(out, Float16)
    } else if transposed {
        b.convolution_transpose_2d(x, w, bias, &transpose)
    } else {
        b.convolution_2d(x, w, bias, &d)
    }
    .map_err(error)?;
    if temporal {
        b.reshape(&y, [out[0], out[1], out[3]]).map_err(error)
    } else {
        Ok(y)
    }
}

/// Core signatures whose accepted attributes have the same semantics since opset 7.
pub(super) fn stable_since_seven(n: &Node) -> bool {
    matches!(
        n.op_type.as_str(),
        "Conv"
            | "MaxPool"
            | "AveragePool"
            | "Concat"
            | "Add"
            | "Relu"
            | "Mul"
            | "GlobalAveragePool"
            | "GlobalMaxPool"
            | "HardSigmoid"
            | "LeakyRelu"
            | "Elu"
            | "Softplus"
            | "Softsign"
    )
}

pub(super) fn op(
    b: &Builder,
    n: &Node,
    version: u64,
    args: &[Tensor],
    materialize: bool,
) -> Result<Tensor> {
    op_with_mask(
        b,
        n,
        version,
        args,
        materialize,
        Mask::None,
        Default::default(),
    )
}

pub(super) fn op_with_mask(
    b: &Builder,
    n: &Node,
    version: u64,
    args: &[Tensor],
    materialize: bool,
    mask: Mask<'_>,
    policy: super::specialize::Normalization,
) -> Result<Tensor> {
    if n.domain() == "ai.onnx.ml" && n.op_type == "TreeEnsemble" && n.overload.is_empty() {
        return tree::lower(b, n, version, args);
    }
    let unsupported = || {
        error(format!(
            "unsupported FP16 signature or attributes {:?}; use standard ONNX static operators",
            n.attributes.keys()
        ))
    };
    // The FP16 schemas lowered below do not change between their most recent
    // revisions and opset 29. Do not equate the model import with a new schema.
    let compatible = (7..13).contains(&version) && stable_since_seven(n);
    if !n.is_default_domain()
        || !n.overload.is_empty()
        || n.has_runtime_artifact()
        || !(compatible || (13..=29).contains(&version))
    {
        return Err(unsupported());
    }
    // MIL takes explicit leading and trailing padding for each spatial axis.
    let normalized;
    let n = if matches!(n.op_type.as_str(), "Conv" | "MaxPool" | "AveragePool")
        && let Some(mode @ ("SAME_UPPER" | "SAME_LOWER" | "VALID")) =
            n.attr("auto_pad").and_then(|a| a.as_str())
    {
        normalized = spatial_padding(n, args, mode)?;
        &normalized
    } else {
        n
    };
    let only = |names: &[&str]| n.attributes.keys().all(|s| names.contains(&s.as_str()));
    // MIL scalar activation parameters are stored in FP16.
    let parameter = |name, default| {
        n.attr(name).map_or(Ok(default), |a| {
            a.as_float()
                .filter(|&v| half::f16::from_f32(v).is_finite())
                .ok_or_else(|| {
                    error(format!(
                        "{} requires finite FP16-range {name}. Check the activation attributes",
                        n.op_type
                    ))
                })
        })
    };
    let axis = || {
        n.attr("axis")
            .map_or(Ok(-1), |a| a.as_int().ok_or_else(unsupported))
    };
    match (n.op_type.as_str(), args) {
        // StateRead and StateReplace project to ordinary identity edges.
        ("Identity", [x]) if n.attributes.is_empty() => Ok(*x),
        ("SwiGLU" | "GeGLU", [x, up]) if x.shape() == up.shape() => {
            use nxrt_ir::standard_math::{Math, gated};
            let activated = match gated(n, version) {
                Some(Math::SwiGlu { .. }) => transformer::swish(b, x, parameter("alpha", 1.)?),
                Some(Math::GeGlu { tanh: true }) => Activation::GeluTanh.apply(b, x),
                Some(Math::GeGlu { tanh: false }) => Activation::Gelu.apply(b, x),
                _ => return Err(unsupported()),
            };
            activated.and_then(|gate| b.multiplication(&gate, up))
        }
        ("Gelu", [x]) if version >= 20 && only(&["approximate"]) => {
            let mode = match n.attr("approximate").map(|a| a.as_str()) {
                None | Some(Some("none")) => Activation::Gelu,
                Some(Some("tanh")) => Activation::GeluTanh,
                _ => return Err(unsupported()),
            };
            mode.apply(b, x)
        }
        ("RotaryEmbedding", [x, cos, sin]) if version >= 23 => {
            return transformer::rotary(b, n, x, cos, sin);
        }
        ("Attention", [q, k, v])
            if version >= 23
                && only(&[
                    "is_causal",
                    "left_window_size",
                    "right_window_size",
                    "scale",
                    "q_num_heads",
                    "kv_num_heads",
                    "softcap",
                ])
                && n.attr("softcap").is_none_or(|v| v.as_float() == Some(0.)) =>
        {
            let causal = match n.attr("is_causal").map(|a| a.as_int()) {
                None | Some(Some(0)) => false,
                Some(Some(1)) => true,
                _ => return Err(unsupported()),
            };
            let scale = n
                .attr("scale")
                .map(|a| a.as_float().ok_or_else(unsupported))
                .transpose()?;
            let mut window = nxrt_ep_api::attention_window::AttentionWindow::from_node(n, version)?;
            if causal {
                window.right = Some(0);
            }
            let mask = match mask {
                Mask::None if window.is_active() => Mask::Window(window, 0),
                _ if window.is_active() => return Err(unsupported()),
                other => other,
            };
            let heads = |key| {
                n.attr(key)
                    .and_then(|a| a.as_int())
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&h| h > 0)
                    .ok_or_else(unsupported)
            };
            if q.shape().len() == 3 {
                let h = heads("q_num_heads")?;
                let kh = heads("kv_num_heads")?;
                let split = |x: &Tensor, count: usize| -> Result<Tensor> {
                    let &[batch, rows, width] = x.shape() else {
                        return Err(unsupported());
                    };
                    if width == 0 || !width.is_multiple_of(count) {
                        return Err(unsupported());
                    }
                    let x = b
                        .reshape(x, [batch, rows, count, width / count])
                        .map_err(error)?;
                    b.transpose(&x, [0, 2, 1, 3]).map_err(error)
                };
                let y = attention(
                    b,
                    &split(q, h)?,
                    &split(k, kh)?,
                    &split(v, kh)?,
                    scale,
                    mask,
                    policy.stabilize_attention,
                )?;
                let &[batch, _, rows, depth] = y.shape() else {
                    return Err(unsupported());
                };
                let width = h.checked_mul(depth).ok_or_else(unsupported)?;
                let y = b.transpose(&y, [0, 2, 1, 3]).map_err(error)?;
                return b.reshape(&y, [batch, rows, width]).map_err(error);
            }
            // Rank-four inputs already expose heads. Explicit metadata
            // may confirm that geometry but must never reinterpret it.
            for (name, tensor) in [("q_num_heads", q), ("kv_num_heads", k), ("kv_num_heads", v)] {
                if n.attr(name).is_some() && tensor.shape().get(1) != Some(&heads(name)?) {
                    return Err(unsupported());
                }
            }
            return attention(b, q, k, v, scale, mask, policy.stabilize_attention);
        }
        ("Tanh", [x]) if only(&[]) => b.tanh(x),
        ("HardSigmoid", [x]) if only(&["alpha", "beta"]) => {
            b.hard_sigmoid(x, parameter("alpha", 0.2)?, parameter("beta", 0.5)?)
        }
        ("HardSwish", [x]) if version >= 14 && only(&[]) => {
            let gate = b.hard_sigmoid(x, 1. / 6., 0.5).map_err(error)?;
            b.multiplication(x, &gate)
        }
        ("Elu", [x]) if only(&["alpha"]) => b.elu(x, parameter("alpha", 1.)?),
        ("LeakyRelu", [x]) if only(&["alpha"]) => b.leaky_relu(x, parameter("alpha", 0.01)?),
        ("Softplus", [x]) if only(&[]) => {
            // Keep exp inside native FP16 softplus below overflow.
            let positive = b.relu(x).map_err(error)?;
            let negative = b.subtraction(x, &positive).map_err(error)?;
            let tail = b.subtraction(&negative, &positive).map_err(error)?;
            b.addition(&positive, &b.softplus(&tail).map_err(error)?)
        }
        ("Softsign", [x]) if only(&[]) => b.softsign(x),
        ("GlobalAveragePool" | "GlobalMaxPool", [x])
            if only(&[]) && (3..=4).contains(&x.shape().len()) =>
        {
            let axes = &[2, 3][..x.shape().len() - 2];
            if n.op_type == "GlobalMaxPool" {
                b.reduction_maximum(x, axes)
            } else {
                b.reduction_mean(x, axes)
            }
        }
        ("GroupNormalization", _) => return group_norm(b, n, version, args, false),
        ("Conv" | "ConvTranspose", [x, w, rest @ ..]) if rest.len() <= 1 => {
            return convolution(b, n, x, w, rest.first(), materialize);
        }
        ("AveragePool" | "MaxPool", [x]) if x.shape().len() == 4 => {
            let spec = nxrt_ir::pooling::Window2d::parse(n).map_err(error)?;
            let padded;
            let x = if spec.pads == [0; 4] {
                x
            } else {
                // Replication cannot change a maximum when every window
                // intersects the input, even if all activations are negative.
                let [t, l, h, r] = spec.pads;
                if !spec.max || t.max(h) >= spec.kernel[0] || l.max(r) >= spec.kernel[1] {
                    return Err(unsupported());
                }
                padded = b
                    .pad(
                        x,
                        [t, h, l, r].map(|p| p as usize),
                        ane::PadFillMode::Replicate,
                        0.,
                    )
                    .map_err(error)?;
                &padded
            };
            let d = ane::Pooling2dDescriptor::new(
                spec.kernel.map(|v| v as usize),
                spec.strides.map(|v| v as usize),
            );
            if spec.max {
                b.max_pooling_2d(x, &d)
            } else {
                b.avg_pooling_2d(x, &d)
            }
        }
        ("Concat", [x, ..]) if only(&["axis"]) && n.attr("axis").is_some() => {
            let axis =
                nxrt_ir::try_resolve_axis(axis()?, x.shape().len()).ok_or_else(unsupported)?;
            b.concat(&args.iter().collect::<Vec<_>>(), axis, false)
        }
        ("Sub", [x, y]) if only(&[]) => b.subtraction(x, y),
        ("Div", [x, y]) if only(&[]) => b.division(x, y),
        ("Reciprocal", [x]) if only(&[]) => b.reciprocal(x, 0.),
        ("Pow", [x, y]) if only(&[]) => b.power(x, y),
        ("Max", [x, y]) if only(&[]) => b.maximum(x, y),
        ("Erf", [x]) if only(&[]) => b.erf(x),
        ("Abs", [x]) if only(&[]) => b.absolute(x),
        ("Log", [x]) if only(&[]) => b.logarithm(x, 0.),
        ("Log1p", [x]) if version >= 29 && only(&[]) => b.logarithm(x, 1.),
        ("Sqrt", [x]) if only(&[]) => b.square_root(x),

        ("MatMul", [x, y]) if only(&[]) => b.matrix_multiplication(x, y, false, false),
        ("Add", [x, y]) if only(&[]) => b.addition(x, y),
        ("Mul", [x, y]) if only(&[]) => b.multiplication(x, y),
        ("Relu", [x]) if only(&[]) => b.relu(x),
        ("Sigmoid", [x]) if only(&[]) => b.sigmoid(x),
        ("Swish", [x]) if version >= 24 && only(&["alpha"]) => {
            transformer::swish(b, x, parameter("alpha", 1.)?)
        }
        ("Softmax", [x]) if only(&["axis"]) => b.soft_max(x, axis()?),
        ("DepthToSpace" | "SpaceToDepth", [x]) if only(&["blocksize", "mode"]) => {
            use nxrt_ir::space_depth::{Direction, Order, SpaceDepth};
            let spec = SpaceDepth::parse(n, version).map_err(error)?;
            let output = spec.output_shape(x.shape()).map_err(error)?;
            let block = spec.blocksize() as usize;
            match (spec.direction, spec.order) {
                (Direction::DepthToSpace, Order::Dcr) => b.depth_to_space(x, block),
                (Direction::DepthToSpace, Order::Crd) => b.pixel_shuffle(x, block),
                (Direction::SpaceToDepth, Order::Dcr) => b.space_to_depth(x, block),
                (Direction::SpaceToDepth, Order::Crd) => {
                    // With one channel per image MIL's DCR and ONNX CRD coincide.
                    let [batch, channels, h, w] = x.shape() else {
                        return Err(unsupported());
                    };
                    let planes = batch
                        .checked_mul(*channels)
                        .filter(|&n| n <= i32::MAX as usize)
                        .ok_or_else(unsupported)?;
                    let planes = b.reshape(x, [planes, 1, *h, *w]).map_err(error)?;
                    let packed = b.space_to_depth(&planes, block).map_err(error)?;
                    b.reshape(&packed, output)
                }
            }
        }
        ("Transpose", [x]) if only(&["perm"]) => {
            let perm = match n.attr("perm") {
                None => (0..x.shape().len()).rev().collect::<Vec<_>>(),
                Some(a) => a
                    .as_ints()
                    .ok_or_else(unsupported)?
                    .iter()
                    .map(|&i| usize::try_from(i).map_err(|_| unsupported()))
                    .collect::<Result<_>>()?,
            };
            b.transpose(x, perm)
        }
        ("LayerNormalization", [x, scale, rest @ ..])
            if version >= 17
                && rest.len() <= 1
                && only(&["axis", "epsilon", "stash_type"])
                && n.attr("stash_type").is_none_or(|a| a.as_int() == Some(1)) =>
        {
            let a = axis()?;
            let width = *x.shape().last().ok_or_else(unsupported)?;
            let affine = |t: &Tensor| t.shape() == [1] || t.shape() == [width];
            if !(a == -1 || a == x.shape().len() as i64 - 1)
                || !affine(scale)
                || rest.first().is_some_and(|v| !affine(v))
            {
                return Err(unsupported());
            }
            let eps = norm_epsilon(n)?;
            let (stable, eps) =
                super::specialize::stabilize_norm(b, x, &[-1], eps, policy.stabilize_short)
                    .map_err(error)?;
            b.layer_norm(&stable, &[-1], None, None, eps)
                .and_then(|v| b.multiplication(&v, scale))
                .and_then(|v| match rest.first() {
                    Some(bias) => b.addition(&v, bias),
                    None => Ok(v),
                })
        }
        _ => return Err(unsupported()),
    }
    .map_err(error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId, TensorData, static_shape};
    fn graph() -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 18);
        let x = g.create_value(DataType::Float16, static_shape([2, 32]));
        let w = g.create_value(DataType::Float16, static_shape([32, 64]));
        let y = g.create_value(DataType::Float16, static_shape([2, 64]));
        g.add_input(x);
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![32, 64], vec![0; 4096]).into(),
            ),
        );
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w)],
            vec![y],
        ));
        g.add_output(y);
        g
    }
    fn reject(g: &Graph, reason: &str) {
        for materialize in [false, true] {
            let err = plan(g, materialize)
                .err()
                .expect("must decline")
                .to_string();
            assert!(err.contains(reason), "{err}");
        }
    }

    #[test]
    fn identity_can_forward_a_computed_target_but_cannot_duplicate_it() {
        for dtype in [DataType::Float16, DataType::Float32] {
            let ep = crate::AneExecutionProvider {
                allow_fp16_compute: true,
                ..Default::default()
            };
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let [x, a, y, z] =
                std::array::from_fn(|_| g.create_value(dtype, static_shape([1, 16])));
            g.add_input(x);
            for (op, input, output) in [("Identity", x, a), ("Relu", a, y), ("Identity", y, z)] {
                g.insert_node(Node::new(NodeId(0), op, vec![Some(input)], vec![output]));
            }
            for materialize in [false, true] {
                let check = |g: &Graph| ep.partition_plan(g, &Default::default(), materialize);
                g.set_outputs(vec![z]);
                check(&g).unwrap();
                for outputs in [vec![z, y], vec![a, z]] {
                    g.set_outputs(outputs);
                    let err = check(&g).err().unwrap();
                    assert!(err.to_string().contains("aliases"), "{err}");
                }
            }
        }
    }

    fn group_graph(opset: u64) -> (Graph, Option<ValueId>, NodeId) {
        let mut g = Graph::new();
        g.set_opset_import("", opset);
        let x = g.create_named_value("x", DataType::Float16, static_shape([1, 4, 1]));
        let scale = g.create_named_value("scale", DataType::Float16, static_shape([2]));
        let bias = g.create_named_value("bias", DataType::Float16, static_shape([2]));
        let y = g.create_named_value("y", DataType::Float16, static_shape([1, 4, 1]));
        g.set_inputs(vec![x, scale, bias]);
        g.set_outputs(vec![y]);
        let (affine, indices) = if opset >= 21 {
            let indices = g.create_named_value("indices", DataType::Int64, static_shape([4]));
            g.set_initializer(
                indices,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Int64,
                        vec![4],
                        [0i64, 0, 1, 1].map(i64::to_le_bytes).concat(),
                    )
                    .into(),
                ),
            );
            let affine = [scale, bias].map(|input| {
                let out = g.create_value(DataType::Float16, static_shape([4]));
                g.insert_node(Node::new(
                    NodeId(0),
                    "Gather",
                    vec![Some(input), Some(indices)],
                    vec![out],
                ));
                out
            });
            (affine, Some(indices))
        } else {
            ([scale, bias], None)
        };
        let mut node = Node::new(
            NodeId(0),
            "GroupNormalization",
            vec![Some(x), Some(affine[0]), Some(affine[1])],
            vec![y],
        );
        node.attributes
            .insert("num_groups".into(), Attribute::Int(2));
        if opset >= 21 {
            node.attributes
                .insert("stash_type".into(), Attribute::Int(10));
        }
        let normalization = g.insert_node(node);
        (g, indices, normalization)
    }

    #[test]
    fn group_norm_distinguishes_zero_from_half_underflow() {
        for opset in [18, 29] {
            let (mut g, _, id) = group_graph(opset);
            for (epsilon, admitted) in [
                (0., true),
                (f32::from_bits(1), false),
                (half::f16::from_bits(1).to_f32(), true),
            ] {
                g.node_mut(id)
                    .attributes_mut()
                    .insert("epsilon".into(), Attribute::Float(epsilon));
                for materialize in [false, true] {
                    assert_eq!(
                        plan(&g, materialize).is_ok(),
                        admitted,
                        "opset={opset} epsilon={epsilon}"
                    );
                }
            }
        }
    }

    #[test]
    fn group_norm_plans_legacy_and_converted_fp16_affine() {
        for opset in [18, 29] {
            let (g, _, _) = group_graph(opset);
            for materialize in [false, true] {
                let p = plan(&g, materialize).unwrap();
                assert_eq!(p.outputs[0].shape(), [1, 4, 1]);
                let program = p.graph.program(&p.outputs, &[Float16]).unwrap();
                assert_eq!(program.feed_tensors().len(), 3);
                let ops = program.operations();
                assert_eq!(ops.iter().filter(|op| *op == "layer_norm").count(), 1);
                assert!(!ops.iter().any(|op| op == "reduce_mean"));
            }
        }
    }

    #[test]
    fn group_norm_does_not_narrow_the_stash_or_guess_at_gather_indices() {
        let (mut g, indices, normalization) = group_graph(29);
        g.node_mut(normalization)
            .attributes_mut()
            .remove("stash_type");
        reject(&g, "requires input-typed FP16 statistics");
        g.node_mut(normalization)
            .attributes_mut()
            .insert("stash_type".into(), Attribute::Int(10));
        let indices = indices.unwrap();
        g.set_initializer(
            indices,
            WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Int64,
                    vec![4],
                    [0i64, 1, 0, 1].map(i64::to_le_bytes).concat(),
                )
                .into(),
            ),
        );
        reject(&g, "repeating every source item equally in order");
        g.add_input(indices);
        reject(&g, "immutable Int64 indices");
    }
    #[test]
    fn weights_are_embedded_only_when_immutable() {
        let mut g = graph();
        let p = plan(&g, true).unwrap();
        assert_eq!(p.outputs[0].shape(), [2, 64]);
        let program = p.graph.program(&p.outputs, &[Float16]).unwrap();
        assert_eq!(program.feed_tensors().len(), 1);
        let weight = *g.initializers().keys().next().unwrap();
        g.add_input(weight);
        let p = plan(&g, true).unwrap();
        assert_eq!(
            p.graph
                .program(&p.outputs, &[Float16])
                .unwrap()
                .feed_tensors()
                .len(),
            2
        );
    }
    #[test]
    fn rejects_wrong_type_and_shape() {
        let mut g = graph();
        let x = g.inputs()[0];
        g.value_mut(x).set_dtype(DataType::Float32);
        reject(&g, "FP16");
        g.value_mut(x).set_dtype(DataType::Float16);
        g.value_mut(x).set_shape(static_shape([4, 32]));
        reject(&g, "inferred");
    }
    #[test]
    fn rejects_dynamic_or_empty_input() {
        let mut g = graph();
        let x = g.inputs()[0];
        let symbol = g.intern_symbol("batch");
        g.value_mut(x).set_dim(0, nxrt_ir::Dim::Symbolic(symbol));
        reject(&g, "static nonempty");
        g.value_mut(x).set_dim(0, nxrt_ir::Dim::Static(0));
        reject(&g, "static nonempty");
    }
    #[test]
    fn activation_parameters_and_global_pooling_follow_onnx_signatures() {
        for kind in [
            "HardSigmoid",
            "LeakyRelu",
            "Elu",
            "Softplus",
            "Softsign",
            "HardSwish",
        ] {
            let mut g = Graph::new();
            let since = if kind == "HardSwish" { 14 } else { 7 };
            g.set_opset_import("", since);
            let mut value = |shape| g.create_value(DataType::Float16, static_shape(shape));
            let x = value([1, 8, 32]);
            let y = value([1, 8, 32]);
            let z = value([1, 8, 1]);
            g.add_input(x);
            let id = g.insert_node(Node::new(NodeId(0), kind, vec![Some(x)], vec![y]));
            g.insert_node(Node::new(
                NodeId(1),
                "GlobalMaxPool",
                vec![Some(y)],
                vec![z],
            ));
            g.add_output(z);
            for materialize in [false, true] {
                assert_eq!(plan(&g, materialize).unwrap().outputs[0].shape(), [1, 8, 1]);
            }
            g.set_opset_import("", since - 1);
            reject(&g, "opset");
            g.set_opset_import("", 22);
            for bad in [
                Attribute::Int(1),
                Attribute::Float(f32::INFINITY),
                Attribute::Float(1e9),
            ] {
                g.node_mut(id).attributes_mut().insert("alpha".into(), bad);
                reject(&g, "alpha");
            }
        }
    }

    #[test]
    fn rejects_unknown_attributes_and_revisions() {
        let mut g = graph();
        g.set_opset_import("", 12);
        reject(&g, "opset 12");
        g.set_opset_import("", 18);
        g.node_mut(NodeId(0))
            .attributes_mut()
            .insert("transpose".into(), Attribute::Int(1));
        reject(&g, "transpose");
    }

    #[test]
    fn static_fp16_partitions_admit_latest_audited_opset() {
        let mut g = graph();
        g.set_opset_import("", 29);
        assert!(plan(&g, false).is_ok());
        g.set_opset_import("", 30);
        reject(&g, "opset 30");
    }

    #[test]
    fn native_glu_requires_equal_shapes_and_supported_attributes() {
        let b = Builder::new();
        let x = b.placeholder([1, 16], Float16).unwrap();
        let up = b.placeholder([1, 16], Float16).unwrap();
        let narrow = b.placeholder([1, 1], Float16).unwrap();
        for (kind, since) in [("SwiGLU", 28), ("GeGLU", 29)] {
            let mut n = Node::new(
                NodeId(0),
                kind,
                vec![Some(ValueId(0)), Some(ValueId(1))],
                vec![ValueId(2)],
            );
            let result = op(&b, &n, 29, &[x, up], true).unwrap();
            assert_eq!(
                b.program(&[result], &[Float16])
                    .unwrap()
                    .feed_tensors()
                    .len(),
                2
            );
            assert!(op(&b, &n, since - 1, &[x, up], true).is_err());
            assert!(op(&b, &n, 29, &[x, narrow], true).is_err());
            n.attributes.insert("alpha".into(), Attribute::Float(2.0));
            assert_eq!(op(&b, &n, 29, &[x, up], true).is_ok(), kind == "SwiGLU");
            n.attributes
                .insert("alpha".into(), Attribute::Float(f32::INFINITY));
            assert!(op(&b, &n, 29, &[x, up], true).is_err());
        }
    }

    #[test]
    #[ignore = "requires Apple Neural Engine"]
    fn native_glu_on_ane_preserves_gate_order() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use nxrt_ir::{DeviceId, compute_contiguous_strides};
        let shape = [1, 128, 64];
        let strides = compute_contiguous_strides(&shape).unwrap();
        let gate = (0..8192)
            .map(|i| (i % 31) as f32 / 8. - 2.)
            .collect::<Vec<_>>();
        let up = (0..8192)
            .map(|i| (i % 13) as f32 / 8. - 0.5)
            .collect::<Vec<_>>();
        for (kind, alpha) in [
            ("SwiGLU", 1.0),
            ("SwiGLU", 1.702),
            ("SwiGLU", 0.0),
            ("SwiGLU", -1.0),
            ("GeGLU", 1.0),
        ] {
            let mut g = Graph::new();
            g.set_opset_import("", 29);
            let [a, b, y] =
                std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape(shape)));
            g.set_inputs(vec![a, b]);
            g.set_outputs(vec![y]);
            let mut n = Node::new(NodeId(0), kind, vec![Some(a), Some(b)], vec![y]);
            if kind == "SwiGLU" && alpha != 1.0 {
                n.attributes.insert("alpha".into(), Attribute::Float(alpha));
            }
            if kind == "GeGLU" {
                n.attributes
                    .insert("approximate".into(), Attribute::String(b"tanh".to_vec()));
            }
            g.insert_node(n);
            let kernel = crate::AneExecutionProvider::default()
                .compile_fp32_with_fp16_compute(&g)
                .unwrap();
            let inputs = [&gate, &up].map(|v| {
                TensorView::new(
                    DevicePtr(v.as_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                )
            });
            let mut out = vec![0f32; gate.len()];
            let output = TensorMut::new(
                DevicePtrMut(out.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            kernel.execute(&inputs, &mut [output]).unwrap();
            for (i, &x) in gate.iter().enumerate() {
                let act = if kind == "SwiGLU" {
                    x / (1. + (-alpha * x).exp())
                } else {
                    0.5 * x * (1. + (0.7978846 * (x + 0.044715 * x * x * x)).tanh())
                };
                assert!(
                    (out[i] - act * up[i]).abs() < 0.005,
                    "{kind} at {i}: {}",
                    out[i]
                );
            }
        }
    }

    #[test]
    #[ignore = "requires Apple Neural Engine"]
    fn log1p_on_ane_shifts_before_log() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use nxrt_ir::{DeviceId, compute_contiguous_strides};
        let shape = [1, 128, 64];
        let strides = compute_contiguous_strides(&shape).unwrap();
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [x, y] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape(shape)));
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        g.insert_node(Node::new(NodeId(0), "Log1p", vec![Some(x)], vec![y]));
        let kernel = crate::AneExecutionProvider::default()
            .compile_fp32_with_fp16_compute(&g)
            .unwrap();
        let data = (-3..5)
            .map(|i| i as f32 / 4.)
            .cycle()
            .take(shape.iter().product())
            .collect::<Vec<_>>();
        let mut out = vec![0f32; data.len()];
        let input = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let output = TensorMut::new(
            DevicePtrMut(out.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        kernel.execute(&[input], &mut [output]).unwrap();
        for (v, actual) in data.into_iter().zip(out) {
            assert!((v.ln_1p() - actual).abs() < 0.002, "Log1p({v}) = {actual}");
        }
    }

    fn shuffle_node(kind: &str, mode: &str, x: ValueId, y: ValueId) -> Node {
        let mut node = Node::new(NodeId(0), kind, vec![Some(x)], vec![y]);
        node.attributes
            .insert("blocksize".into(), Attribute::Int(2));
        node.attributes
            .insert("mode".into(), Attribute::String(mode.as_bytes().to_vec()));
        node
    }

    #[test]
    fn spatial_shuffle_respects_revisions_and_geometry() {
        let b = Builder::new();
        let x = b.placeholder([2, 3, 16, 24], Float16).unwrap();
        let odd = b.placeholder([2, 3, 15, 24], Float16).unwrap();
        for mode in ["DCR", "CRD"] {
            let pack = shuffle_node("SpaceToDepth", mode, ValueId(0), ValueId(1));
            let unpack = shuffle_node("DepthToSpace", mode, ValueId(1), ValueId(2));
            assert!(op(&b, &pack, 27, &[x], true).is_err());
            assert!(op(&b, &pack, 28, &[odd], true).is_err());
            assert!(op(&b, &unpack, 29, &[x], true).is_err());
            let packed = op(&b, &pack, 28, &[x], true).unwrap();
            assert_eq!(packed.shape(), &[2, 12, 8, 12]);
            let y = op(&b, &unpack, 29, &[packed], true).unwrap();
            assert_eq!(y.shape(), x.shape());
            b.program(&[y], &[Float16]).unwrap();
        }
    }

    #[test]
    #[ignore = "requires Apple Neural Engine"]
    fn spatial_shuffle_on_ane_matches_channel_order() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
        use nxrt_ir::{DeviceId, compute_contiguous_strides};
        let image = [2, 4, 32, 64];
        let packed = [2, 16, 16, 32];
        let data = (0..image.iter().product::<usize>())
            .map(|v| (v % 997) as f32)
            .collect::<Vec<_>>();
        for mode in ["DCR", "CRD"] {
            let mut reference = vec![0.; data.len()];
            for (i, value) in data.iter().enumerate() {
                let (n, c, h, w) = (i / 8192, i / 2048 % 4, i / 64 % 32, i % 64);
                let offset = (h % 2) * 2 + w % 2;
                let k = if mode == "CRD" {
                    c * 4 + offset
                } else {
                    offset * 4 + c
                };
                reference[((n * 16 + k) * 16 + h / 2) * 32 + w / 2] = *value;
            }
            for (kind, src, dst, input, expected) in [
                ("SpaceToDepth", image, packed, &data, &reference),
                ("DepthToSpace", packed, image, &reference, &data),
            ] {
                let mut g = Graph::new();
                g.set_opset_import("", 29);
                let x = g.create_value(DataType::Float32, static_shape(src));
                let y = g.create_value(DataType::Float32, static_shape(dst));
                g.set_inputs(vec![x]);
                g.set_outputs(vec![y]);
                g.insert_node(shuffle_node(kind, mode, x, y));
                let kernel = crate::AneExecutionProvider::default()
                    .compile_fp32_with_fp16_compute(&g)
                    .unwrap();
                let mut out = vec![0f32; data.len()];
                let strides = compute_contiguous_strides(&src).unwrap();
                let out_strides = compute_contiguous_strides(&dst).unwrap();
                let input = TensorView::new(
                    DevicePtr(input.as_ptr().cast()),
                    DataType::Float32,
                    &src,
                    &strides,
                    DeviceId::cpu(),
                );
                let output = TensorMut::new(
                    DevicePtrMut(out.as_mut_ptr().cast()),
                    DataType::Float32,
                    &dst,
                    &out_strides,
                    DeviceId::cpu(),
                );
                kernel.execute(&[input], &mut [output]).unwrap();
                for (i, (actual, expected)) in out.iter().zip(expected).enumerate() {
                    assert_eq!(actual, expected, "{kind} {mode} at {i}");
                }
            }
        }
    }

    #[test]
    fn fp16_sigmoid_scaled_swish_and_log1p_lower_at_opset_29() {
        let b = Builder::new();
        let x = b.placeholder([1, 16], Float16).unwrap();
        for kind in ["Sigmoid", "Swish", "Log1p"] {
            let mut n = Node::new(NodeId(0), kind, vec![None], vec![]);
            let result = op(&b, &n, 29, &[x], true).unwrap();
            assert_eq!(result.shape(), x.shape());
            assert_eq!(
                b.program(&[result], &[Float16])
                    .unwrap()
                    .feed_tensors()
                    .len(),
                1
            );
            if kind == "Log1p" {
                assert!(op(&b, &n, 28, &[x], true).is_err());
                n.attributes.insert("epsilon".into(), Attribute::Float(0.));
                assert!(op(&b, &n, 29, &[x], true).is_err());
            }
            if kind == "Swish" {
                assert!(op(&b, &n, 23, &[x], true).is_err());
                n.attributes.insert("alpha".into(), Attribute::Float(2.0));
                assert_eq!(op(&b, &n, 29, &[x], true).unwrap().shape(), x.shape());
                n.attributes.insert("alpha".into(), Attribute::Float(1e20));
                assert!(op(&b, &n, 29, &[x], true).is_err());
            }
        }
    }

    #[test]
    fn ml_tree_lowers_to_an_input_bound_fp16_program() {
        let mut g = Graph::new();
        g.set_opset_import("ai.onnx.ml", 5);
        let x = g.create_named_value("x", DataType::Float16, static_shape([3, 2]));
        let y = g.create_named_value("y", DataType::Float16, static_shape([3, 1]));
        g.add_input(x);
        g.add_output(y);
        let mut n = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
        n.set_domain("ai.onnx.ml");
        n.attributes.insert("n_targets".into(), Attribute::Int(1));
        for (name, data) in [
            ("tree_roots", vec![0]),
            ("nodes_featureids", vec![1]),
            ("nodes_truenodeids", vec![0]),
            ("nodes_falsenodeids", vec![1]),
            ("nodes_trueleafs", vec![1]),
            ("nodes_falseleafs", vec![1]),
            ("nodes_missing_value_tracks_true", vec![1]),
            ("leaf_targetids", vec![0, 0]),
        ] {
            n.attributes.insert(name.into(), Attribute::Ints(data));
        }
        n.attributes.insert(
            "nodes_modes".into(),
            Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![1], vec![0])),
        );
        for (name, values) in [
            ("nodes_splits", &[0.5f32][..]),
            ("leaf_weights", &[3.0f32, -2.0][..]),
        ] {
            n.attributes.insert(
                name.into(),
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float16,
                    vec![values.len()],
                    values
                        .iter()
                        .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                        .collect(),
                )),
            );
        }
        let id = g.insert_node(n);
        for transform in [0, 1, 2, 3, 4] {
            g.node_mut(id)
                .attributes_mut()
                .insert("post_transform".into(), Attribute::Int(transform));
            let p = plan(&g, true).unwrap();
            assert_eq!(p.outputs.len(), 1);
            assert_eq!(p.outputs[0].shape(), [3, 1]);
            assert_eq!(
                p.graph
                    .program(&p.outputs, &[Float16])
                    .unwrap()
                    .feed_tensors()
                    .len(),
                1
            );
        }
        g.node_mut(id)
            .attributes_mut()
            .insert("nodes_featureids".into(), Attribute::Ints(vec![2]));
        reject(&g, "input width is 2");
    }
    #[test]
    fn ml_forest_compiles_multiple_fp16_roots_and_sparse_targets() {
        let mut g = Graph::new();
        g.set_opset_import("ai.onnx.ml", 5);
        let x = g.create_named_value("x", DataType::Float16, static_shape([2, 1]));
        let y = g.create_named_value("y", DataType::Float16, static_shape([2, 2]));
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "TreeEnsemble", vec![Some(x)], vec![y]);
        node.set_domain("ai.onnx.ml");
        node.attributes
            .insert("n_targets".into(), Attribute::Int(2));
        for (name, data) in [
            ("tree_roots", vec![0, 1, 2]),
            ("nodes_featureids", vec![0, 0, 0]),
            ("nodes_truenodeids", vec![0, 1, 3]),
            ("nodes_falsenodeids", vec![0, 2, 3]),
            ("nodes_trueleafs", vec![1; 3]),
            ("nodes_falseleafs", vec![1; 3]),
            ("leaf_targetids", vec![0, 0, 1, 0]),
        ] {
            node.attributes.insert(name.into(), Attribute::Ints(data));
        }
        node.attributes.insert(
            "nodes_modes".into(),
            Attribute::Tensor(TensorData::from_raw(DataType::Uint8, vec![3], vec![0; 3])),
        );
        for (name, values) in [
            ("nodes_splits", &[0.0, 0.5, 0.0][..]),
            ("leaf_weights", &[2048.0, 1.0, 2.0, -2048.0][..]),
        ] {
            node.attributes.insert(
                name.into(),
                Attribute::Tensor(TensorData::from_raw(
                    DataType::Float16,
                    vec![values.len()],
                    values
                        .iter()
                        .flat_map(|&f| half::f16::from_f32(f).to_le_bytes())
                        .collect(),
                )),
            );
        }
        let id = g.insert_node(node);
        // The private undefined-probability encoding cannot be consumed
        // by another MIL operator before the FP16 surface is decoded.
        let mut nested = g.clone();
        nested.set_opset_import("", 29);
        nested
            .node_mut(id)
            .attributes_mut()
            .insert("post_transform".into(), Attribute::Int(3));
        let z = nested.create_named_value("z", DataType::Float16, static_shape([2, 2]));
        nested.insert_node(Node::new(NodeId(0), "Relu", vec![Some(y)], vec![z]));
        nested.set_outputs(vec![z]);
        reject(&nested, "terminal output");
        for aggregate in [1, 2, 3] {
            g.node_mut(id)
                .attributes_mut()
                .insert("aggregate_function".into(), Attribute::Int(aggregate));
            for transform in [0, 1, 2, 3, 4] {
                g.node_mut(id)
                    .attributes_mut()
                    .insert("post_transform".into(), Attribute::Int(transform));
                let p = plan(&g, true).unwrap();
                assert_eq!(p.outputs[0].shape(), [2, 2]);
                assert_eq!(
                    p.graph
                        .program(&p.outputs, &[Float16])
                        .unwrap()
                        .feed_tensors()
                        .len(),
                    1
                );
            }
        }
        g.node_mut(id)
            .attributes_mut()
            .insert("aggregate_function".into(), Attribute::Int(0));
        reject(&g, "not exactly representable");
        g.node_mut(id)
            .attributes_mut()
            .insert("tree_roots".into(), Attribute::Ints(vec![0, 1, 2, 2]));
        let p = plan(&g, true).unwrap();
        assert_eq!(p.outputs[0].shape(), [2, 2]);
        p.graph.program(&p.outputs, &[Float16]).unwrap();
        g.node_mut(id)
            .attributes_mut()
            .insert("aggregate_function".into(), Attribute::Int(1));
        g.node_mut(id)
            .attributes_mut()
            .insert("tree_roots".into(), Attribute::Ints(vec![0; 257]));
        reject(&g, "MIL budget");
    }

    #[test]
    fn convolution_preserves_output_order_and_requires_static_weights() {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        let x = g.create_value(DataType::Float16, static_shape([1, 2, 5, 6]));
        let w = g.create_value(DataType::Float16, static_shape([4, 1, 2, 3]));
        let y = g.create_value(DataType::Float16, static_shape([1, 4, 5, 6]));
        let z = g.create_value(DataType::Float16, static_shape([1, 4, 2, 3]));
        g.add_input(x);
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![4, 1, 2, 3], vec![0; 48]).into(),
            ),
        );
        let mut conv = Node::new(NodeId(0), "Conv", vec![Some(x), Some(w)], vec![y]);
        conv.attributes.insert("group".into(), Attribute::Int(2));
        conv.attributes
            .insert("pads".into(), Attribute::Ints(vec![0, 2, 1, 0]));
        g.insert_node(conv);
        let mut pool = Node::new(NodeId(1), "AveragePool", vec![Some(y)], vec![z]);
        for key in ["strides", "kernel_shape"] {
            pool.attributes
                .insert(key.into(), Attribute::Ints(vec![2, 2]));
        }
        g.insert_node(pool);
        g.add_output(z);
        g.add_output(y);
        for materialize in [false, true] {
            let p = plan(&g, materialize).unwrap();
            assert_eq!(p.outputs[0].shape(), [1, 4, 2, 3]);
            assert_eq!(p.outputs[1].shape(), [1, 4, 5, 6]);
            if materialize {
                assert_eq!(
                    p.graph
                        .program(&p.outputs, &[Float16; 2])
                        .unwrap()
                        .feed_tensors()
                        .len(),
                    1
                );
            }
        }
        g.add_input(w);
        reject(&g, "immutable");
    }

    #[test]
    fn same_padding_splits_odd_totals_by_direction() {
        let b = Builder::new();
        let input = b.placeholder([1, 8, 6, 7], Float16).unwrap();
        let mut n = Node::new(NodeId(0), "MaxPool", vec![], vec![]);
        n.attributes
            .insert("kernel_shape".into(), Attribute::Ints(vec![3, 2]));
        n.attributes
            .insert("strides".into(), Attribute::Ints(vec![2, 2]));
        for (mode, expected) in [
            ("SAME_UPPER", [0, 0, 1, 1]),
            ("SAME_LOWER", [1, 1, 0, 0]),
            ("VALID", [0; 4]),
        ] {
            let explicit = spatial_padding(&n, &[input], mode).unwrap();
            assert_eq!(explicit.attr("pads").unwrap().as_ints().unwrap(), expected);
        }
        n.attributes
            .insert("pads".into(), Attribute::Ints(vec![0; 4]));
        assert!(spatial_padding(&n, &[input], "SAME_UPPER").is_err());
    }

    #[test]
    fn rejects_truncated_weight() {
        let mut g = graph();
        let w = *g.initializers().keys().next().unwrap();
        g.set_initializer(
            w,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float16, vec![32, 64], vec![0; 2]).into(),
            ),
        );
        reject(&g, "invalid initializer");
    }
}
