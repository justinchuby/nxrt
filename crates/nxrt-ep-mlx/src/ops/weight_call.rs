//! MLX weight operators v1. Only mathematical operands cross this boundary.
//! A source plan may additionally retain a dense fallback and a local TopK
//! certificate. Neither can be supplied by a serialized private call.
use super::{conv, packed, qdq};
use crate::engine::{MlxError, NodeDesc, Src, TranslationContext};
use crate::registry::{
    ClaimResult, NodeView, OpDomain, OpRegistration, OpRegistry, SemanticState, is_int_index,
    is_mlx_float,
};
use crate::sys::ort;
use crate::{deny, require};

pub(crate) const DOMAIN: &str = "pkg.nxrt._private.mlx";
const EAGER: &str = "Validate encoded weight geometry and routing before Metal dispatch";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Family {
    Packed,
    Qdq,
}

#[derive(Clone, Copy)]
pub(crate) struct Signature {
    pub name: &'static str,
    pub consumer: &'static str,
    pub(super) family: Family,
    pub required: usize,
    pub max: usize,
}
use Family::{Packed, Qdq};
const fn signature(
    name: &'static str,
    consumer: &'static str,
    family: Family,
    required: usize,
    max: usize,
) -> Signature {
    Signature {
        name,
        consumer,
        family,
        required,
        max,
    }
}
static OPS: [Signature; 8] = [
    signature("PackedMatMul", "MatMul", Packed, 2, 2),
    signature("PackedGemm", "Gemm", Packed, 2, 3),
    signature("PackedGroupedMatMul", "GroupedMatMul", Packed, 3, 4),
    signature("PackedGather", "Gather", Packed, 2, 2),
    signature("PackedConv", "Conv", Packed, 2, 3),
    signature("QdqMatMul", "MatMul", Qdq, 2, 2),
    signature("QdqGemm", "Gemm", Qdq, 2, 3),
    signature("QdqGroupedMatMul", "GroupedMatMul", Qdq, 3, 4),
];
impl Signature {
    pub fn weight(self) -> usize {
        usize::from(self.consumer != "Gather")
    }
    fn arity(self) -> std::ops::RangeInclusive<usize> {
        // QDQ extends [X,W] with [W_scale,W_zero?,X_scale?,X_zero?]
        // before the consumer-specific ports. Keep holes in these four slots.
        match self.family {
            Packed => self.required..=self.max,
            Qdq if self.required == 2 => 3..=self.max + 4,
            Qdq => self.required + 4..=self.max + 4,
        }
    }
}

pub(crate) fn register(registry: &mut OpRegistry) {
    for spec in OPS {
        registry.register_eager(
            OpRegistration {
                semantic_state: SemanticState::Stateless,
                domain: OpDomain::Exact(DOMAIN, 1),
                op_type: spec.name,
                handler: execute,
                claim,
            },
            EAGER,
        );
    }
}

fn find(name: &str) -> Option<Signature> {
    OPS.into_iter().find(|s| s.name == name)
}

// Reject unknown attributes including any attempted route certificate.
// Missing optional attributes retain the corresponding ONNX defaults.
fn attributes(node: &NodeView, spec: Signature) -> ClaimResult {
    use ort::{
        ORT_OP_ATTR_FLOAT as F, ORT_OP_ATTR_INT as I, ORT_OP_ATTR_INTS as IS,
        ORT_OP_ATTR_STRING as S,
    };
    let bank: &[(&str, ort::OrtOpAttrType)] = match spec.family {
        Packed => &[
            ("bank_format", S),
            ("bank_shape", IS),
            ("weight_shape", IS),
            ("weight_views", IS),
        ],
        Qdq => &[
            ("weight_transposed", I),
            ("w_axis", I),
            ("w_block_size", I),
            ("x_axis", I),
            ("x_block_size", I),
        ],
    };
    let attrs: &[(&str, ort::OrtOpAttrType)] = match spec.consumer {
        "Gemm" => &[("transA", I), ("transB", I), ("alpha", F), ("beta", F)],
        "GroupedMatMul" => &[("transB", I)],
        "Gather" => &[("axis", I)],
        "Conv" => &[
            ("group", I),
            ("strides", IS),
            ("pads", IS),
            ("dilations", IS),
            ("kernel_shape", IS),
            ("auto_pad", S),
        ],
        _ => &[],
    };
    let mut seen = 0;
    for &(name, ty) in bank.iter().chain(attrs) {
        let actual = node.attr_type(name);
        if actual == ort::ORT_OP_ATTR_UNDEFINED {
            continue;
        }
        require!(
            actual == ty,
            "{} attribute {name} must have type {ty}",
            spec.name
        );
        seen += 1;
    }
    require!(
        node.num_attributes() == Some(seen),
        "{} v1 contains unknown attributes. Supply only encoded geometry and consumer attributes",
        spec.name
    );
    require!(
        spec.consumer != "Gather" || matches!(node.int_attr("axis", 0), 0 | -2),
        "PackedGather v1 only selects rows along axis 0 or -2"
    );
    for key in ["transA", "transB"] {
        require!(
            matches!(node.int_attr(key, 0), 0 | 1),
            "{} expects {key} to be 0 or 1",
            spec.name
        );
    }
    Ok(())
}

fn claim(node: &NodeView) -> ClaimResult {
    let Some(spec) = find(&node.op_type()) else {
        deny!("unknown MLX encoded weight operator")
    };
    require!(
        spec.arity().contains(&node.num_inputs())
            && node.num_outputs() == 1
            && node.input_present(0)
            && node.input_present(1),
        "{} v1 requires {:?} inputs and one output",
        spec.name,
        spec.arity()
    );
    attributes(node, spec)?;
    let Some(y) = node.output_info(0) else {
        deny!("{} requires typed output metadata", spec.name)
    };
    require!(
        is_mlx_float(y.dtype),
        "{} requires FP32, FP16 or BF16 output",
        spec.name
    );
    if spec.family == Packed {
        require!(
            node.input_info(spec.weight()).is_some_and(|p| p.dtype
                == ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
                && p.shape.len() == 1),
            "{} requires a rank-one UINT8 bank",
            spec.name
        );
        let (_, shape) = node.ints_attr("bank_shape");
        let (_, logical) = node.ints_attr("weight_shape");
        let (_, views) = node.ints_attr("weight_views");
        if spec.consumer == "Conv" {
            let (has_strides, strides) = node.ints_attr("strides");
            let (has_pads, pads) = node.ints_attr("pads");
            require!(
                conv::packed_pointwise_profile(
                    &logical,
                    node.int_attr("group", 1),
                    has_strides.then_some(strides.as_slice()),
                    has_pads.then_some(pads.as_slice())
                ),
                "PackedConv requires a pointwise ungrouped filter with unit stride and zero padding"
            );
        }
        require!(
            packed::valid_wire(
                spec.consumer,
                &node.string_attr("bank_format", ""),
                &shape,
                &logical,
                &views
            ),
            "{} has invalid packed format, geometry or view order",
            spec.name
        );
    } else {
        require!(
            qdq::valid_wire(node, y.dtype, spec.consumer),
            "{} requires compatible quantized codes, FP32 scales and typed zero points",
            spec.name
        );
    }
    if spec.consumer == "Gather" || spec.consumer == "GroupedMatMul" {
        let index = if spec.consumer == "Gather" {
            1
        } else if spec.family == Packed {
            2
        } else {
            6
        };
        require!(
            node.input_info(index)
                .is_some_and(|v| is_int_index(v.dtype)),
            "{} requires integer indices",
            spec.name
        );
    }
    if spec.consumer != "Gather" && (spec.family == Packed || !node.input_present(4)) {
        require!(
            node.input_info(0).is_some_and(|v| v.dtype == y.dtype),
            "{} expects X and Y to have matching types",
            spec.name
        );
    }
    if spec.max > spec.required && node.num_inputs() == *spec.arity().end() {
        let i = node.num_inputs() - 1;
        require!(
            !node.input_present(i) || node.input_info(i).is_some_and(|v| v.dtype == y.dtype),
            "{} bias must match the result dtype",
            spec.name
        );
    }
    Ok(())
}

fn family(node: &NodeDesc) -> Option<Family> {
    match (&node.packed_weight, &node.qdq) {
        (Some(_), None) => Some(Packed),
        (None, Some(_)) => Some(Qdq),
        _ => None,
    }
}

impl Signature {
    pub(crate) fn matches(&self, node: &NodeDesc) -> bool {
        family(node) == Some(self.family)
            && match node.domain.as_str() {
                "" => node.op_type == self.consumer,
                DOMAIN => node.op_type == self.name && node.since_version == 1,
                _ => false,
            }
    }
}

fn selected(node: &NodeDesc) -> Option<&'static Signature> {
    if !node.domain.is_empty() {
        return None;
    }
    let family = family(node)?;
    OPS.iter()
        .find(|s| s.family == family && s.consumer == node.op_type)
}

pub(crate) fn selected_name(node: &NodeDesc) -> Option<&'static str> {
    selected(node).map(|s| s.name)
}

fn lower(node: &NodeDesc, spec: &Signature) -> Option<NodeDesc> {
    let mut call = NodeDesc::new(
        spec.name.into(),
        DOMAIN.into(),
        1,
        crate::registry::CompileShapeSafety::EagerOnly { reason: EAGER },
    );
    call.name = node.name.clone();
    call.node_id = node.node_id;
    call.inputs = node.inputs.clone();
    call.outputs = node.outputs.clone();
    call.ints = node.ints.clone();
    call.floats = node.floats.clone();
    call.strings = node.strings.clone();
    call.int_arrays = node.int_arrays.clone();
    match spec.family {
        Packed => node
            .packed_weight
            .as_ref()?
            .encode(&mut call, spec.weight()),
        Qdq => node.qdq.as_ref()?.encode(&mut call),
    }
    Some(call)
}

/// Compile once, after discovery has finished. Direct calls retain no dense
/// weight. The original graph keeps its fallback for ordinary live declines.
pub(crate) fn prepare(node: &mut NodeDesc) -> Result<Option<&'static Signature>, String> {
    let direct = node.domain == DOMAIN;
    let spec = if direct {
        OPS.iter().find(|s| s.name == node.op_type)
    } else {
        selected(node)
    };
    let Some(spec) = spec else { return Ok(None) };
    let mut call = if direct {
        node.clone()
    } else {
        lower(node, spec).ok_or_else(|| {
            format!(
                "{} lost its encoded operands during lowering. Rebuild the source plan",
                spec.name
            )
        })?
    };
    if call.since_version != 1
        || !spec.arity().contains(&call.inputs.len())
        || call.outputs.len() != 1
        || call.inputs[..2].iter().any(|v| v.source == Src::Absent)
    {
        return Err(format!(
            "{} requires v1 and {:?} input slots with X and W present",
            spec.name,
            spec.arity()
        ));
    }
    match spec.family {
        Packed => {
            let weight = packed::FusedWeight::from_call(
                &call,
                spec.consumer,
                spec.weight(),
                node.packed_weight.as_deref(),
            )
            .ok_or_else(|| {
                format!(
                    "{}: invalid packed layout. Check bank_shape, weight_shape and weight_views",
                    spec.name
                )
            })?;
            node.packed_weight = Some(Box::new(weight));
        }
        Qdq => {
            if call.inputs.len() < 6 {
                call.inputs.resize_with(6, crate::engine::TensorRef::absent);
            }
            let product = qdq::QuantizedMatMul::from_call(&call).ok_or_else(|| {
                format!(
                    "{}: check QDQ scale ports, zero points and transpose",
                    spec.name
                )
            })?;
            node.qdq = Some(Box::new(product));
            if direct {
                call.inputs.drain(2..6);
                node.inputs = call.inputs;
            }
        }
    }
    Ok(Some(spec))
}

fn execute(ctx: &mut TranslationContext, node: &NodeDesc) -> Result<(), MlxError> {
    // A pre-lowered call is mandatory. It has no optional discovery receipt.
    let spec = node
        .binding
        .and_then(|binding| binding.weight(node))
        .copied()
        .or_else(|| selected(node).copied())
        .or_else(|| find(&node.op_type))
        .ok_or("unknown MLX private weight call")?;
    let executed = match spec.family {
        Qdq => qdq::execute(ctx, node)?,
        Packed if spec.consumer == "Conv" => {
            if let Some(y) = conv::packed_execute(ctx, node)? {
                ctx.bind(&node.outputs[0], y);
                true
            } else {
                false
            }
        }
        Packed => packed::execute(ctx, node)?,
    };
    if node.domain.is_empty() {
        if !executed {
            // The selected source still has the genuine logical operands.
            // Do not dispatch the private key recursively on a live decline.
            return crate::registry::source_handler(node)?(ctx, node);
        }
        #[cfg(feature = "fusion-ablation")]
        ctx.record_dispatch(match spec.family {
            Qdq => crate::fusion::Rules::MlxQdq,
            Packed => crate::fusion::packed_rule(node),
        });
    } else if !executed {
        return Err(format!(
            "{} cannot execute this live geometry on the selected device. Use a supported Metal layout or export the original ONNX graph",
            spec.name
        ));
    }
    Ok(())
}

#[cfg(all(test, feature = "fusion-ablation"))]
#[path = "../../tests/weight_cases/mod.rs"]
mod weight_cases;

#[cfg(all(test, feature = "fusion-ablation"))]
mod tests;
