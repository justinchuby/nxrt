//! Spatial calls retain ONNX convolution or normalization attributes.
//! Filter axes and nearest-neighbor doubling are explicit in the call.
use super::sequence::{base, parent};
use super::*;
use nxrt_ep_api::registry::select_contiguous_node;
use nxrt_ir::{Attribute, operator::Operator};

pub(in crate::drift::graph) enum Spatial {
    Group {
        node: Node,
        alpha: f32,
        epsilon: f32,
    },
    Conv {
        node: Node,
        ohwi: bool,
        doubled: bool,
    },
}
impl Spatial {
    pub(in crate::drift::graph) fn conv(
        g: &Graph,
        n: &Node,
        filter: Option<ValueId>,
        source: Option<ValueId>,
    ) -> Node {
        let mut op = base(
            g,
            n,
            if source.is_some() {
                "ResizeConv"
            } else {
                "Filter"
            },
        );
        if let Some(x) = source {
            op.set_input(0, Some(x));
        }
        if let Some(w) = filter {
            op.set_input(1, Some(w));
        }
        op.attributes.insert(
            "filter_ohwi".into(),
            Attribute::Int(filter.is_some().into()),
        );
        op.attributes.insert(
            "transposed".into(),
            Attribute::Int((n.op_type == "ConvTranspose").into()),
        );
        op
    }
    pub(in crate::drift::graph) fn group(g: &Graph, n: &Node, a: &group::Activation) -> Node {
        let mut op = base(g, n, "GroupSwish").with_outputs(vec![Some(a.output)]);
        op.attributes
            .insert("swish_alpha".into(), Attribute::Float(a.alpha));
        op
    }
}
impl Operator<'_> for Spatial {
    fn decode(g: &Graph, n: &Node) -> Option<Self> {
        let [Some(y)] = n.outputs() else {
            return None;
        };
        if n.op_type == "GroupSwish" {
            let (mut node, v) = parent(g, n, "GroupNormalization")?;
            let alpha = node.attributes.remove("swish_alpha")?.as_float()?;
            if !alpha.is_finite()
                || !matches!(node.inputs(), [Some(_), Some(_), Some(_)])
                || node
                    .input_values()
                    .chain(node.output_values())
                    .any(|v| g.value(v).dtype() != DataType::Float32)
            {
                return None;
            }
            let epsilon = group::aligned_group(g, &node, v)?;
            return Some(Self::Group {
                node,
                alpha,
                epsilon,
            });
        }
        let doubled = match n.op_type.as_str() {
            "ResizeConv" => true,
            "Filter" => false,
            _ => return None,
        };
        let transposed = match n.attr("transposed")?.as_int()? {
            0 => false,
            1 => true,
            _ => return None,
        };
        let (mut node, version) = parent(g, n, if transposed { "ConvTranspose" } else { "Conv" })?;
        node.attributes.remove("transposed");
        let ohwi = match node.attributes.remove("filter_ohwi")?.as_int()? {
            0 => false,
            1 => true,
            _ => return None,
        };
        if (!doubled && !ohwi)
            || (doubled && transposed)
            || !matches!(node.inputs(), [Some(_), Some(_)] | [Some(_), Some(_), _])
        {
            return None;
        }
        let dtype = g.value(*y).dtype();
        if g.value(node.inputs()[0]?).dtype() != dtype
            || !matches!(
                dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
            || ohwi && dtype != DataType::Float32
        {
            return None;
        }
        for v in [node.inputs()[0]?, node.inputs()[1]?, *y] {
            let shape = logical_shape(g, v).ok()?;
            if shape.len() != 4
                || shape.contains(&0)
                || nxrt_ir::checked_numel(&shape)? > i32::MAX as usize / 4
            {
                return None;
            }
        }
        if doubled {
            // The private input is the image before Resize. Check the exact
            // logical Conv geometry without allocating the doubled image.
            if ohwi || node.input_values().any(|id| g.value(id).dtype() != dtype) {
                return None;
            }
            let mut shapes = node
                .input_values()
                .map(|id| logical_shape(g, id).ok())
                .collect::<Option<Vec<_>>>()?;
            let [_, _, h, w] = shapes[0].as_mut_slice() else {
                return None;
            };
            if (*h).max(*w) > 1 << 23 {
                return None;
            }
            *h *= 2;
            *w *= 2;
            let mut conv = node.clone();
            if matches!(conv.inputs(), [_, _, None]) {
                conv.set_inputs(conv.inputs()[..2].to_vec());
            }
            if !crate::region::spatial::doubled_geometry(
                &conv,
                version,
                &shapes,
                &logical_shape(g, *y).ok()?,
                dtype != DataType::Float32,
            ) {
                return None;
            }
        }
        Some(Self::Conv {
            node,
            ohwi,
            doubled,
        })
    }
}
pub(super) fn select(g: &Graph, n: &Node) -> Option<Kernel> {
    if !matches!(n.op_type.as_str(), "GroupSwish" | "ResizeConv" | "Filter") {
        return None;
    }
    select_contiguous_node::<Spatial>(g, n)
        .map(Box::new)
        .map(Kernel::Spatial)
}
