//! Standard ONNX shape-only dimension transforms.

use crate::{checked_numel, try_resolve_axis};

/// Match standard descriptor queries before interpreting their attributes.
/// The caller still checks placement and the supported opset ceiling.
pub fn is_descriptor_query(node: &crate::Node, opset: u64) -> bool {
    if !node.is_default_domain()
        || opset < 1
        || !matches!(node.inputs(), [Some(_)])
        || !matches!(node.outputs(), [Some(_)])
    {
        return false;
    }
    match node.op_type.as_str() {
        "Shape" => node.attributes.iter().all(|(name, value)| {
            opset >= 15
                && matches!(name.as_str(), "start" | "end")
                && matches!(value, crate::Attribute::Int(_))
        }),
        "Size" => node.attributes.is_empty(),
        _ => false,
    }
}

/// Decode the optional integer bounds of an ONNX Shape node.
pub fn shape_bounds(node: &crate::Node) -> Result<(i64, Option<i64>), String> {
    let integer = |name| match node.attr(name) {
        None => Ok(None),
        Some(crate::Attribute::Int(value)) => Ok(Some(*value)),
        Some(_) => Err(format!(
            "Shape: `{name}` must be an integer; repair the ONNX attribute"
        )),
    };
    Ok((integer("start")?.unwrap_or(0), integer("end")?))
}

/// Resolve the ONNX Shape slice from the rank alone. Negative endpoints
/// count from the end and a reversed interval yields an empty vector.
pub fn shape_axes(
    rank: usize,
    start: i64,
    end: Option<i64>,
) -> Result<std::ops::Range<usize>, String> {
    let rank = i64::try_from(rank).map_err(|_| format!("Shape: input rank {rank} exceeds i64"))?;
    let clamp = |index: i64| {
        let index = if index < 0 { index + rank } else { index };
        index.clamp(0, rank) as usize
    };
    let start = clamp(start);
    Ok(start..clamp(end.unwrap_or(rank)).max(start))
}

/// ONNX Size counts logical elements, even when a dimension is zero.
pub fn element_count(dims: &[usize]) -> Result<i64, String> {
    checked_numel(dims)
        .and_then(|count| i64::try_from(count).ok())
        .ok_or_else(|| {
            format!(
                "Size: element count for shape {dims:?} exceeds the addressable Int64 range; reduce the tensor dimensions"
            )
        })
}

/// Resolve a concrete Reshape target. Zero copies the input extent at the
/// same position unless `allow_zero` is set. Exactly one `-1` may infer an
/// integral dimension from a nonzero product of the remaining extents.
pub fn reshape(input: &[usize], target: &[i64], allow_zero: bool) -> Result<Vec<usize>, String> {
    let elements = checked_numel(input).ok_or_else(|| {
        format!("input shape {input:?} overflows the element count; reduce its dimensions")
    })?;
    let mut inferred = None;
    let mut output = Vec::with_capacity(target.len());
    for (axis, &extent) in target.iter().enumerate() {
        let dimension = match extent {
            -1 if inferred.is_none() => {
                inferred = Some(axis);
                1
            }
            -1 => return Err("at most one target dimension may be -1; supply other extents".into()),
            0 if !allow_zero => *input.get(axis).ok_or_else(|| {
                format!(
                    "target 0 at axis {axis} has no corresponding input dimension; supply its extent explicitly"
                )
            })?,
            _ => usize::try_from(extent).map_err(|_| {
                format!("target dimension {extent} at axis {axis} is not addressable; supply a nonnegative extent")
            })?,
        };
        output.push(dimension);
    }
    let known = checked_numel(&output).ok_or_else(|| {
        format!("target shape {target:?} overflows the element count; reduce its dimensions")
    })?;
    if let Some(axis) = inferred {
        if known == 0 || !elements.is_multiple_of(known) {
            return Err(format!(
                "cannot infer target axis {axis}: {elements} input elements cannot be divided exactly by the known target product {known}; supply compatible dimensions"
            ));
        }
        output[axis] = elements / known;
    } else if elements != known {
        return Err(format!(
            "target shape {target:?} has {known} elements but input {input:?} has {elements}; supply compatible dimensions"
        ));
    }
    Ok(output)
}

/// Insert singleton dimensions in output coordinates, preserving the order
/// and representation of all input dimensions (concrete or symbolic).
pub fn unsqueeze<T: Clone>(input: &[T], axes: &[i64], one: T) -> Result<Vec<T>, String> {
    let rank = input.len().checked_add(axes.len()).ok_or_else(|| {
        format!(
            "input rank {} plus {} inserted axes overflows; supply fewer axes",
            input.len(),
            axes.len()
        )
    })?;
    let mut inserted = vec![false; rank];
    for &axis in axes {
        let normalized = try_resolve_axis(axis, rank).ok_or_else(|| {
            format!(
                "axis {axis} is out of range for output rank {rank}; supply a valid output axis"
            )
        })?;
        if std::mem::replace(&mut inserted[normalized], true) {
            return Err(format!(
                "axis {normalized} is specified more than once (raw axis {axis}); supply distinct output axes"
            ));
        }
    }
    let mut input = input.iter().cloned();
    Ok(inserted
        .into_iter()
        .map(|insert| {
            if insert {
                one.clone()
            } else {
                input.next().expect("one unmarked slot per input axis")
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_queries_require_the_exact_standard_signature() {
        use crate::{Attribute, Node, NodeId, ValueId};
        let mut shape = Node::new(NodeId(0), "Shape", vec![Some(ValueId(0))], vec![ValueId(1)]);
        assert!(is_descriptor_query(&shape, 1));
        shape.attributes.insert("start".into(), Attribute::Int(1));
        assert!(!is_descriptor_query(&shape, 14));
        assert!(is_descriptor_query(&shape, 15));
        shape
            .attributes
            .insert("start".into(), Attribute::Float(1.0));
        assert!(!is_descriptor_query(&shape, 29));
        let size = Node::new(NodeId(1), "Size", vec![Some(ValueId(0))], vec![ValueId(1)]);
        assert!(is_descriptor_query(&size, 29));
        assert!(!is_descriptor_query(&size.with_domain("vendor"), 29));
    }

    #[test]
    fn descriptor_queries_clamp_and_preserve_empty_extents() {
        assert_eq!(shape_axes(4, -2, Some(-1)).unwrap(), 2..3);
        assert_eq!(shape_axes(4, i64::MIN, Some(i64::MAX)).unwrap(), 0..4);
        assert_eq!(shape_axes(4, 3, Some(1)).unwrap(), 3..3);
        assert_eq!(shape_axes(0, 0, None).unwrap(), 0..0);
        assert_eq!(element_count(&[]).unwrap(), 1);
        assert_eq!(element_count(&[usize::MAX, 2, 0]).unwrap(), 0);
        assert!(element_count(&[usize::MAX, 2]).is_err());
    }

    #[test]
    fn reshape_requires_a_unique_exact_inferred_extent() {
        assert_eq!(reshape(&[2, 6], &[0, -1, 2], false).unwrap(), [2, 3, 2]);
        assert_eq!(reshape(&[0, 3], &[-1, 3], false).unwrap(), [0, 3]);
        assert_eq!(reshape(&[usize::MAX, 2, 0], &[0], true).unwrap(), [0]);
        assert!(reshape(&[3], &[-1, 2], false).is_err());
        assert!(reshape(&[0, 3], &[0, -1], true).is_err());
        assert!(reshape(&[1], &[-1, -1], false).is_err());
    }

    #[test]
    fn unsqueeze_normalizes_against_output_rank_before_detecting_duplicates() {
        assert_eq!(unsqueeze(&[2, 3], &[3, -4], 1).unwrap(), [1, 2, 3, 1]);
        let error = unsqueeze(&[2, 3], &[1, -3], 1).unwrap_err();
        assert!(
            error.contains("axis 1 is specified more than once"),
            "{error}"
        );
        assert!(error.contains("raw axis -3"), "{error}");
    }
}
