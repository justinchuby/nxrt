//! QDQ v1 packs quantization parameters into ordinary tensor ports.
//! The optional weight cast follows DequantizeLinear, before the product.
use super::*;
use crate::engine::{OutRef, TensorRef};

fn valid_operand(node: &NodeView, data: usize, scale: usize, weight: bool, rank: usize) -> bool {
    let (Some(codes), Some(scales)) = (node.input_info(data), node.input_info(scale)) else {
        return false;
    };
    let supported = matches!(
        codes.dtype,
        ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 | ort::ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8
    ) || crate::engine::packed4_signed(codes.dtype).is_some()
        || (weight && Format::from_onnx(codes.dtype).is_some());
    supported
        && codes.shape.len() == rank
        && scales.dtype == FLOAT
        && (!node.input_present(scale + 1)
            || node
                .input_info(scale + 1)
                .is_some_and(|zero| zero.dtype == codes.dtype && zero.shape == scales.shape))
}

pub(in crate::ops) fn valid_wire(
    node: &NodeView,
    y: ort::ONNXTensorElementDataType,
    op: &str,
) -> bool {
    let grouped = op == "GroupedMatMul";
    let Some(w) = node.input_info(1) else {
        return false;
    };
    let cast = if y == FLOAT {
        None
    } else {
        super::super::quant::mlx_float_dtype(y)
    };
    let transpose = node.int_attr("weight_transposed", 0);
    (!grouped || (y == FLOAT && transpose == 0))
        && matches!(transpose, 0 | 1)
        && weight_product_supported(Format::from_onnx(w.dtype).is_some(), cast, y)
        && valid_operand(node, 1, 2, true, if grouped { 3 } else { 2 })
        && if node.input_present(4) {
            valid_operand(node, 0, 4, false, 2)
        } else {
            !node.input_present(5)
        }
}

impl QuantizedMatMul {
    pub(in crate::ops) fn encode(&self, call: &mut NodeDesc) {
        let tail = call.inputs.split_off(2);
        for (slot, prefix, operand) in [(1, "w", Some(&self.w)), (0, "x", self.x.as_ref())] {
            if let Some(dq) = operand {
                call.inputs[slot] = dq.inputs[0].clone();
                call.inputs.push(dq.inputs[1].clone());
                call.inputs
                    .push(dq.inputs.get(2).cloned().unwrap_or_else(TensorRef::absent));
                for attr in ["axis", "block_size"] {
                    if let Some(&v) = dq.ints.get(attr) {
                        call.ints.insert(format!("{prefix}_{attr}"), v);
                    }
                }
            } else {
                call.inputs
                    .extend([TensorRef::absent(), TensorRef::absent()]);
            }
        }
        call.inputs.extend(tail);
        call.ints.insert(
            "weight_transposed".into(),
            i64::from(self.weight_transposed),
        );
    }

    pub(in crate::ops) fn from_call(call: &NodeDesc) -> Option<Self> {
        let operand = |data: usize, scale: usize, prefix: &str| {
            let mut dq = NodeDesc::new(
                "DequantizeLinear".into(),
                String::new(),
                29,
                call.compile_shape_safety,
            );
            dq.inputs = vec![call.inputs[data].clone(), call.inputs[scale].clone()];
            if call.inputs[scale + 1].source != Src::Absent {
                dq.inputs.push(call.inputs[scale + 1].clone());
            }
            for attr in ["axis", "block_size"] {
                if let Some(&v) = call.ints.get(&format!("{prefix}_{attr}")) {
                    dq.ints.insert(attr.into(), v);
                }
            }
            dq.outputs.push(OutRef {
                name: String::new(),
                external: false,
                ctx_index: 0,
                otype: FLOAT,
            });
            dq
        };
        if call.inputs.get(2)?.source == Src::Absent
            || (call.inputs[4].source == Src::Absent && call.inputs[5].source != Src::Absent)
        {
            return None;
        }
        let weight_transposed = match call.ints.get("weight_transposed").copied().unwrap_or(0) {
            0 => false,
            1 => true,
            _ => return None,
        };
        let dtype = call.outputs[0].otype;
        let weight_cast = if dtype == FLOAT {
            None
        } else {
            Some(super::super::quant::mlx_float_dtype(dtype)?)
        };
        Some(Self {
            x: (call.inputs[4].source != Src::Absent).then(|| operand(0, 4, "x")),
            w: operand(1, 2, "w"),
            weight_cast,
            weight_transposed,
        })
    }
}
