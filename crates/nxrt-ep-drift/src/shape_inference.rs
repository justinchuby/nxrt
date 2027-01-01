use super::*;

pub(super) fn opcode(node: &Node, opset: u64) -> Option<Lowering> {
    let (lowering, minimum) = match node.op_type.as_str() {
        "Add" => (
            Lowering::Elementwise {
                code: ADD_CODE,
                inputs: 2,
            },
            7,
        ),
        "Mul" => (
            Lowering::Elementwise {
                code: MUL_CODE,
                inputs: 2,
            },
            7,
        ),
        "Div" => (Lowering::Elementwise { code: 2, inputs: 2 }, 7),
        "Pow" => (Lowering::Elementwise { code: 3, inputs: 2 }, 7),
        "Cos" => (Lowering::Elementwise { code: 4, inputs: 1 }, 7),
        "Sin" => (Lowering::Elementwise { code: 5, inputs: 1 }, 7),
        "Neg" => (Lowering::Elementwise { code: 6, inputs: 1 }, 6),
        "Sigmoid" => (Lowering::Elementwise { code: 7, inputs: 1 }, 6),
        "Sqrt" => (Lowering::Elementwise { code: 8, inputs: 1 }, 6),
        "Abs" => (
            Lowering::Elementwise {
                code: 20,
                inputs: 1,
            },
            6,
        ),
        "Exp" => (
            Lowering::Elementwise {
                code: 21,
                inputs: 1,
            },
            6,
        ),
        "Log" => (
            Lowering::Elementwise {
                code: 22,
                inputs: 1,
            },
            6,
        ),
        "Tanh" => (
            Lowering::Elementwise {
                code: 23,
                inputs: 1,
            },
            6,
        ),
        "Ceil" => (
            Lowering::Elementwise {
                code: 24,
                inputs: 1,
            },
            6,
        ),
        "Floor" => (
            Lowering::Elementwise {
                code: 25,
                inputs: 1,
            },
            6,
        ),
        "Relu" => (
            Lowering::Elementwise {
                code: 26,
                inputs: 1,
            },
            6,
        ),
        "HardSwish" => (
            Lowering::Elementwise {
                code: 27,
                inputs: 1,
            },
            14,
        ),
        "Sign" => (
            Lowering::Elementwise {
                code: 28,
                inputs: 1,
            },
            9,
        ),
        "Mish" => (
            Lowering::Elementwise {
                code: 30,
                inputs: 1,
            },
            18,
        ),
        "Reciprocal" => (
            Lowering::Elementwise {
                code: 31,
                inputs: 1,
            },
            6,
        ),
        "Softsign" => (
            Lowering::Elementwise {
                code: 32,
                inputs: 1,
            },
            1,
        ),
        "Tan" => (
            Lowering::Elementwise {
                code: 33,
                inputs: 1,
            },
            7,
        ),
        "Sinh" => (
            Lowering::Elementwise {
                code: 34,
                inputs: 1,
            },
            9,
        ),
        "Cosh" => (
            Lowering::Elementwise {
                code: 35,
                inputs: 1,
            },
            9,
        ),
        "Atan" => (
            Lowering::Elementwise {
                code: 36,
                inputs: 1,
            },
            7,
        ),
        "Asinh" => (
            Lowering::Elementwise {
                code: 37,
                inputs: 1,
            },
            9,
        ),
        "Asin" => (
            Lowering::Elementwise {
                code: 64,
                inputs: 1,
            },
            7,
        ),
        "Acos" => (
            Lowering::Elementwise {
                code: 65,
                inputs: 1,
            },
            7,
        ),
        "Acosh" => (
            Lowering::Elementwise {
                code: 66,
                inputs: 1,
            },
            9,
        ),
        "Atanh" => (
            Lowering::Elementwise {
                code: 67,
                inputs: 1,
            },
            9,
        ),
        "Erf" => (
            Lowering::Elementwise {
                code: 68,
                inputs: 1,
            },
            9,
        ),
        "Shrink"
            if node.attributes.iter().all(|(name, value)| {
                matches!(name.as_str(), "bias" | "lambd") && value.as_float().is_some()
            }) =>
        {
            (Lowering::Layout(LayoutOp::Shrink), 9)
        }
        "Round" => (
            Lowering::Elementwise {
                code: 50,
                inputs: 1,
            },
            11,
        ),
        "Softplus" => (
            Lowering::Elementwise {
                code: unary_shader::SOFTPLUS_OPCODE,
                inputs: 1,
            },
            1,
        ),
        "Gelu" if node.attributes.keys().all(|key| key == "approximate") => {
            let code = match node.attr("approximate") {
                None => 38,
                Some(value) if value.as_str() == Some("none") => 38,
                Some(value) if value.as_str() == Some("tanh") => 39,
                _ => return None,
            };
            (Lowering::Elementwise { code, inputs: 1 }, 20)
        }
        "Sub" => (
            Lowering::Elementwise {
                code: SUB_CODE,
                inputs: 2,
            },
            7,
        ),
        "Concat"
            if node.attributes.len() == 1
                && node.attr("axis").and_then(|a| a.as_int()).is_some() =>
        {
            (Lowering::Concat, 4)
        }
        "Transpose"
            if node.attributes.iter().all(|(name, value)| {
                name == "perm" && matches!(value, nxrt_ir::Attribute::Ints(_))
            }) =>
        {
            (Lowering::Layout(LayoutOp::Transpose), 1)
        }
        "Softmax" | "LogSoftmax" | "Hardmax"
            if node
                .attributes
                .iter()
                .all(|(name, value)| name == "axis" && value.as_int().is_some()) =>
        {
            let op = match node.op_type.as_str() {
                "LogSoftmax" => LayoutOp::LogSoftmax,
                "Hardmax" => LayoutOp::Hardmax,
                _ => LayoutOp::Softmax,
            };
            let minimum = if node.op_type == "LogSoftmax" { 1 } else { 13 };
            (Lowering::Layout(op), minimum)
        }
        "LRN" => (Lowering::Layout(LayoutOp::LrnHeight), 1),
        "LpNormalization"
            if node
                .attributes
                .iter()
                .all(|(name, value)| match name.as_str() {
                    "axis" => value.as_int().is_some(),
                    "p" => matches!(value.as_int(), Some(1 | 2)),
                    _ => false,
                }) =>
        {
            (Lowering::Layout(LayoutOp::LpNormalization), 1)
        }
        "MeanVarianceNormalization"
            if node
                .attributes
                .keys()
                .all(|name| matches!(name.as_str(), "axes" | "epsilon")) =>
        {
            (Lowering::Layout(LayoutOp::MeanVarianceNormalization), 29)
        }
        "ReduceMean"
            if opset <= 17
                && node
                    .attributes
                    .iter()
                    .all(|(name, value)| match name.as_str() {
                        "axes" => matches!(value, nxrt_ir::Attribute::Ints(_)),
                        "keepdims" => matches!(value.as_int(), Some(0 | 1)),
                        _ => false,
                    }) =>
        {
            (Lowering::Layout(LayoutOp::Mean), 1)
        }
        "MatMul" => (Lowering::MatMul, 1),
        _ => return None,
    };
    let inputs = match lowering {
        Lowering::Elementwise { inputs, .. } => inputs,
        Lowering::MatMul => 2,
        Lowering::Layout(_) => 1,
        Lowering::Concat => node.inputs().len(),
    };
    if !matches!(node.domain(), "" | "ai.onnx")
        || opset < minimum
        || inputs == 0
        || node.inputs().len() != inputs
        || node.inputs().iter().any(Option::is_none)
        || node.outputs().len() != 1
        || (!matches!(lowering, Lowering::Concat | Lowering::Layout(_))
            && node.op_type != "Gelu"
            && !node.attributes.is_empty())
    {
        return None;
    }
    Some(lowering)
}

pub(super) fn drift_shape(shapes: &[Vec<usize>]) -> Option<Vec<i32>> {
    let (first, rest) = shapes.split_first()?;
    if rest.iter().any(|shape| shape != first) {
        return None;
    }
    checked_dims(first)
}

// A standalone Constant has no activation inputs. Its output still costs
// the full payload size when a graph cannot fold it into a consumer.
pub(super) fn constant_bytes(node: &Node, opset: u64) -> Option<u64> {
    if !node.is_default_domain()
        || node.op_type != "Constant"
        || opset == 0
        || !node.inputs().is_empty()
        || !matches!(node.outputs(), [Some(_)])
        || node.attributes.len() != 1
    {
        return None;
    }
    if opset < 12 && node.attr("value").is_none() {
        return None;
    }
    let value = nxrt_ep_ops::constant::numeric_value(node)?;
    let bytes = value.checked_expected_bytes()?;
    (value.dtype.byte_size() != 0
        && !value.dtype.is_sub_byte()
        && bytes == value.data.as_slice().len())
    .then_some(bytes as u64)
}

pub(super) fn checked_dims(shape: &[usize]) -> Option<Vec<i32>> {
    let mut elements = 1usize;
    shape
        .iter()
        .map(|&dim| {
            elements = elements.checked_mul(dim)?;
            (dim > 0 && elements <= (i32::MAX - 3) as usize).then_some(dim as i32)
        })
        .collect()
}

pub(super) fn bhwc(shape: &[usize]) -> Option<[i32; 4]> {
    let mut padded = [1; 4];
    padded
        .get_mut(4usize.checked_sub(shape.len())?..)?
        .copy_from_slice(&checked_dims(shape)?);
    Some(padded)
}

/// Collapse adjacent dimensions on each side of a dense split or join.
/// The native axis and all strides stay identical across every port.
pub(super) fn axis_view(shape: &[usize], axis: usize) -> Option<([i32; 4], usize)> {
    let &extent = shape.get(axis)?;
    if shape.len() <= 4 {
        return Some((bhwc(shape)?, 4 - shape.len() + axis));
    }
    let outer = nxrt_ir::checked_numel(&shape[..axis])?;
    let inner = nxrt_ir::checked_numel(&shape[axis + 1..])?;
    Some((bhwc(&[outer, extent, inner])?, 2))
}

#[test]
fn dense_axis_views_preserve_strides() {
    let shape = [2, 3, 4, 5, 6];
    assert_eq!(axis_view(&shape, 0), Some(([1, 1, 2, 360], 2)));
    assert_eq!(axis_view(&shape, 2), Some(([1, 6, 4, 30], 2)));
    assert_eq!(axis_view(&shape, 4), Some(([1, 120, 6, 1], 2)));
    assert_eq!(axis_view(&shape, 5), None);
    assert_eq!(axis_view(&[2, usize::MAX, 1, 1, 1], 3), None);
    assert_eq!(axis_view(&[2, 3, 4], 2), Some(([1, 2, 3, 4], 3)));
}

pub(super) struct ConcatShape {
    pub(super) output: Vec<usize>,
    pub(super) axis: i32,
}

pub(super) fn concat_shape(node: &Node, shapes: &[Vec<usize>]) -> Option<ConcatShape> {
    let (axis, output) = concat::output_shape(node.attr("axis")?.as_int()?, shapes)?;
    bhwc(&output)?;
    Some(ConcatShape {
        axis: (4 - output.len() + axis) as i32,
        output,
    })
}

pub(super) struct LayoutShape {
    pub(super) input: [i32; 4],
    pub(super) permutation: [i32; 4],
    pub(super) output: Vec<usize>,
    pub(super) native_op: LayoutOp,
}

pub(super) fn layout_shape(
    op: LayoutOp,
    node: &Node,
    opset: u64,
    shapes: &[Vec<usize>],
) -> Option<LayoutShape> {
    use nxrt_ir::Attribute;
    let [shape] = shapes else { return None };
    let input = bhwc(shape)?;
    let rank = shape.len();
    let mut permutation = [0, 1, 2, 3];
    let mut output = shape.clone();
    let mut native_op = op;
    let is_last = |axis: i64| rank != 0 && (axis == -1 || axis == rank as i64 - 1);
    match op {
        LayoutOp::Transpose => {
            let axes = match node.attr("perm") {
                Some(Attribute::Ints(axes)) => axes.clone(),
                None => (0..rank as i64).rev().collect(),
                _ => return None,
            };
            if axes.len() != rank {
                return None;
            }
            let mut seen = [false; 4];
            for (output_axis, axis) in axes.into_iter().enumerate() {
                let axis = usize::try_from(axis).ok()?;
                let dim = *shape.get(axis)?;
                if seen[axis] {
                    return None;
                }
                seen[axis] = true;
                output[output_axis] = dim;
                permutation[4 - rank + output_axis] = (4 - rank + axis) as i32;
            }
        }
        LayoutOp::Softmax => {
            if !is_last(node.attr("axis").and_then(Attribute::as_int).unwrap_or(-1)) {
                return None;
            }
        }
        LayoutOp::LogSoftmax | LayoutOp::Hardmax => {
            let default_axis = if opset < 13 { 1 } else { -1 };
            let raw_axis = node
                .attr("axis")
                .and_then(Attribute::as_int)
                .unwrap_or(default_axis);
            let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank).ok()?[0];
            permutation = if opset < 13 {
                let extent = |dims: &[usize]| {
                    i32::try_from(
                        dims.iter()
                            .try_fold(1_usize, |n, dim| n.checked_mul(*dim))?,
                    )
                    .ok()
                };
                [3, extent(&shape[..axis])?, extent(&shape[axis..])?, 0]
            } else {
                [(4 - rank + axis) as i32, 0, 0, 0]
            };
        }
        LayoutOp::LrnHeight | LayoutOp::LrnWidth | LayoutOp::LrnChannels => {
            native_op = match rank {
                4 => LayoutOp::LrnHeight,
                3 => LayoutOp::LrnWidth,
                2 => LayoutOp::LrnChannels,
                _ => return None,
            };
            let mut size = None;
            let mut alpha = 0.0001_f32;
            let mut beta = 0.75_f32;
            let mut bias = 1.0_f32;
            for (name, attr) in &node.attributes {
                match name.as_str() {
                    "size" => size = i32::try_from(attr.as_int()?).ok().filter(|&n| n > 0),
                    "alpha" => alpha = attr.as_float()?,
                    "beta" => beta = attr.as_float()?,
                    "bias" => bias = attr.as_float()?,
                    _ => return None,
                }
            }
            permutation = [
                size?,
                alpha.to_bits() as i32,
                beta.to_bits() as i32,
                bias.to_bits() as i32,
            ];
        }
        LayoutOp::LpNormalization => {
            let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(-1);
            let axis = nxrt_ir::squeeze::normalize_axes(&[axis], rank).ok()?[0];
            let power = node.attr("p").and_then(Attribute::as_int).unwrap_or(2);
            permutation = [(4 - rank + axis) as i32, i32::try_from(power).ok()?, 0, 0];
        }
        LayoutOp::MeanVarianceNormalization => {
            use nxrt_ep_api::mean_variance_normalization::Attributes;
            let attributes = Attributes::parse(node).ok()?;
            let axes = attributes.reduction_mask(rank).ok()?;
            let mut mask = 0;
            for (axis, reduce) in axes.into_iter().enumerate() {
                mask |= i32::from(reduce) << (4 - rank + axis);
            }
            // The scalar's single element is its own reduction group.
            permutation = [mask.max(1), attributes.epsilon.to_bits() as i32, 0, 0];
        }
        LayoutOp::Shrink => {
            let bias = node
                .attr("bias")
                .and_then(Attribute::as_float)
                .unwrap_or(0.0);
            let lambd = node
                .attr("lambd")
                .and_then(Attribute::as_float)
                .unwrap_or(0.5);
            permutation = [bias.to_bits() as i32, lambd.to_bits() as i32, 0, 0];
        }
        LayoutOp::Mean => {
            match node.attr("axes") {
                Some(Attribute::Ints(axes)) if axes.len() == 1 && is_last(axes[0]) => {}
                Some(Attribute::Ints(axes)) if axes.is_empty() && rank == 1 => {}
                None if rank == 1 => {}
                _ => return None,
            }
            output.pop()?;
            if node
                .attr("keepdims")
                .and_then(Attribute::as_int)
                .unwrap_or(1)
                == 1
            {
                output.push(1);
            }
        }
    }
    Some(LayoutShape {
        input,
        permutation,
        output,
        native_op,
    })
}

pub(super) struct BroadcastShape {
    pub(super) left: [i32; 4],
    pub(super) right: [i32; 4],
    pub(super) output_bhwc: [i32; 4],
    pub(super) output: Vec<usize>,
}

pub(super) type BroadcastViews = (Vec<usize>, Vec<[i32; 4]>, [i32; 4]);

// Fold adjacent dense axes only when every operand repeats on both or
// varies on both. Unit output axes are immaterial. Preserve logical shapes
// for validation and metadata, and bind the same buffers without expansion.
pub(super) fn folded_broadcast(shapes: &[impl AsRef<[usize]>]) -> Option<BroadcastViews> {
    let output = shapes.iter().try_fold(Vec::new(), |out, shape| {
        nxrt_ir::broadcast_shapes(&out, shape.as_ref()).ok()
    })?;
    let dims = checked_dims(&output)?;
    let mut ports = vec![[1; 4]; shapes.len()];
    let mut view = [1; 4];
    let mut slot = 3usize;
    for (offset, &extent) in dims.iter().rev().enumerate() {
        if extent == 1 {
            continue;
        }
        let varies = |shape: &[usize]| shape.iter().rev().nth(offset).is_some_and(|&d| d != 1);
        if view[slot] != 1
            && shapes
                .iter()
                .zip(&ports)
                .any(|(s, p)| varies(s.as_ref()) != (p[slot] != 1))
        {
            slot = slot.checked_sub(1)?;
        }
        view[slot] *= extent;
        for (s, p) in shapes.iter().zip(&mut ports) {
            if varies(s.as_ref()) {
                p[slot] *= extent;
            }
        }
    }
    Some((output, ports, view))
}

// An axis with a single distinct non-unit extent has a known set of
// varying operands, even for a shared symbol. It can disappear when the
// symbol specializes to one. Independent extents get their own slot since
// either operand could become the singleton. Concrete binding always
// rebuilds the views with folded_broadcast.
pub(super) fn broadcast_fits_wire(shapes: &[impl AsRef<[nxrt_ir::Dim]>]) -> bool {
    use nxrt_ir::Dim;
    if let Some(concrete) = shapes
        .iter()
        .map(|s| as_static_shape(s.as_ref()))
        .collect::<Option<Vec<_>>>()
    {
        return folded_broadcast(&concrete).is_some();
    }
    if shapes.len() > usize::BITS as usize {
        return false;
    }
    let rank = shapes.iter().map(|s| s.as_ref().len()).max().unwrap_or(0);
    let mut slots = 0;
    let mut previous = None;
    let mut minimum = 1usize;
    for axis in 0..rank {
        let mut varying = 0usize;
        let mut known = None;
        let mut first = None;
        let mut uncertain = false;
        for (port, shape) in shapes.iter().enumerate() {
            let Some(&dim) = shape.as_ref().iter().rev().nth(axis) else {
                continue;
            };
            if dim == Dim::Static(1) {
                continue;
            }
            if let Some(n) = dim.as_static()
                && known.replace(n).is_some_and(|old| old != n)
            {
                return false;
            }
            uncertain |= *first.get_or_insert(dim) != dim;
            varying |= 1 << port;
        }
        if varying == 0 {
            continue;
        }
        minimum = minimum.saturating_mul(known.unwrap_or(1));
        if uncertain || previous != Some(varying) {
            slots += 1;
        }
        previous = (!uncertain).then_some(varying);
    }
    slots <= 4 && minimum <= (i32::MAX - 3) as usize
}

#[test]
fn symbolic_broadcast_bounds_each_possible_stride_pattern() {
    use nxrt_ir::{
        Dim::{Static as D, Symbolic},
        SymbolId,
    };
    let b = Symbolic(SymbolId(0));
    let t = Symbolic(SymbolId(1));
    let x = [b, t, D(3), D(4), D(5), D(6)];
    assert!(broadcast_fits_wire(&[&x[..], &[D(6)]]));
    assert!(broadcast_fits_wire(&[
        &x[..],
        &[b, t, D(1), D(1), D(1), D(1)],
        &[D(6)]
    ]));
    assert!(!broadcast_fits_wire(&[&x[..], &[D(7)]]));
    assert!(!broadcast_fits_wire(&[
        &x[..],
        &[b, D(1), D(3), D(1), D(5), D(1)]
    ]));
    // Independent symbols can choose a different singleton on each axis.
    assert!(!broadcast_fits_wire(&[[b; 5], [t; 5]]));
}

#[test]
fn folded_broadcast_respects_each_operand_stride() {
    let x = [2, 3, 4, 5, 8];
    let b = [1, 3, 1, 1, 8];
    let (logical, ports, view) = folded_broadcast(&[x, b]).unwrap();
    assert_eq!(logical, x);
    assert_eq!(view, [2, 3, 20, 8]);
    assert_eq!(ports, [view, [1, 3, 1, 8]]);
    assert!(folded_broadcast(&[x, b, [2, 3, 4, 1, 8]]).is_none());
    assert!(folded_broadcast(&[x, [1, 3, 1, 5, 1]]).is_none());
    assert!(folded_broadcast(&[x, [1, 1, 4, 6, 1]]).is_none());
    assert!(folded_broadcast(&[[65536, 1, 1, 1, 1], [1, 1, 1, 1, 65536]]).is_none());
}

pub(super) fn broadcast_shape(shapes: &[impl AsRef<[usize]>]) -> Option<BroadcastShape> {
    let [lhs, rhs] = shapes else { return None };
    let (lhs, rhs) = (lhs.as_ref(), rhs.as_ref());
    if lhs == rhs {
        // Preserve the original flat layout for equal-shaped binaries, including
        // ONNX ranks beyond the four-dimensional Drift broadcast geometry.
        let dimensions = checked_dims(lhs)?;
        let flat = [1, 1, 1, dimensions.into_iter().product()];
        return Some(BroadcastShape {
            left: flat,
            right: flat,
            output_bhwc: flat,
            output: lhs.to_vec(),
        });
    }
    let rank = lhs.len().max(rhs.len());
    if rank > 4 {
        let (output, ports, output_bhwc) = folded_broadcast(shapes)?;
        return Some(BroadcastShape {
            left: ports[0],
            right: ports[1],
            output,
            output_bhwc,
        });
    }
    let left = bhwc(lhs)?;
    let right = bhwc(rhs)?;
    let output_bhwc = lowering_binary::broadcast_output(left, right).ok()?;
    let output = output_bhwc
        .into_iter()
        .skip(4 - rank)
        .map(|dim| dim as usize)
        .collect::<Vec<_>>();
    checked_dims(&output)?;
    Some(BroadcastShape {
        left,
        right,
        output_bhwc,
        output,
    })
}

pub(super) struct MatMulShape {
    pub(super) batch: i32,
    pub(super) right_batch: i32,
    pub(super) rows: i32,
    pub(super) inner: i32,
    pub(super) columns: i32,
    pub(super) output: Vec<usize>,
}

pub(super) fn matmul_shape(shapes: &[Vec<usize>]) -> Option<MatMulShape> {
    let [left, right] = shapes else { return None };
    let [prefix @ .., rows, inner] = left.as_slice() else {
        return None;
    };
    let [right_prefix @ .., right_inner, columns] = right.as_slice() else {
        return None;
    };
    let right_is_shared =
        right_prefix.len() <= prefix.len() && right_prefix.iter().all(|dim| *dim == 1);
    if inner != right_inner || (!right_is_shared && prefix != right_prefix) {
        return None;
    }
    checked_dims(left)?;
    checked_dims(right)?;
    let mut output = prefix.to_vec();
    output.extend([*rows, *columns]);
    checked_dims(&output)?;
    let batch = i32::try_from(prefix.iter().product::<usize>()).ok()?;
    Some(MatMulShape {
        batch,
        right_batch: if right_is_shared { 1 } else { batch },
        rows: *rows as i32,
        inner: *inner as i32,
        columns: *columns as i32,
        output,
    })
}
