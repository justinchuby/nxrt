use super::*;
use crate::scan::ScanSpec;

/// Check a detached Scan body and infer all parent results before mutating
/// a builder. Only the common time dimension belongs to the parent scope.
/// Per-step tensors have concrete shapes, even for an empty sequence.
pub fn tensor_scan_outputs<D: Clone + From<Dim> + PartialEq + std::fmt::Debug>(
    body: &Graph,
    spec: &ScanSpec,
    inputs: &[(DataType, &[D])],
) -> Result<Vec<(DataType, Vec<D>)>, String> {
    detached_body(body, false)?;
    interface(body, spec, inputs)
}

fn interface<D: Clone + From<Dim> + PartialEq + std::fmt::Debug>(
    body: &Graph,
    spec: &ScanSpec,
    inputs: &[(DataType, &[D])],
) -> Result<Vec<(DataType, Vec<D>)>, String> {
    let n = spec.carries;
    if spec.inputs.is_empty()
        || n.checked_add(spec.inputs.len()) != Some(inputs.len())
        || inputs.len() != body.inputs().len()
        || n.checked_add(spec.outputs.len()) != Some(body.outputs().len())
        || body.outputs().is_empty()
    {
        return Err(fail(format!(
            "Scan with {n} carries, {} sliced inputs and {} stacked outputs needs matching body ports, got {} inputs and {} outputs",
            spec.inputs.len(),
            spec.outputs.len(),
            body.inputs().len(),
            body.outputs().len()
        )));
    }
    let mut time = None;
    for (i, (&(dtype, shape), &formal)) in inputs.iter().zip(body.inputs()).enumerate() {
        let (ty, dims) = tensor(body, formal)?;
        let mut row = shape.to_vec();
        if i >= n {
            let rule = spec.inputs[i - n];
            let axis = rule.resolve(shape.len()).ok_or_else(|| {
                fail(format!(
                    "Scan scan_input_axes[{}]={} is out of range for rank {}",
                    i - n,
                    rule.axis(),
                    shape.len()
                ))
            })?;
            let extent = row.remove(axis);
            if time.as_ref().is_some_and(|first| first != &extent) {
                return Err(fail(format!(
                    "Scan input {i} has extent {extent:?} on axis {axis}, use one common iteration dimension for every sequence"
                )));
            }
            time = Some(extent);
        }
        if dtype != ty
            || dims.iter().any(|d| !d.is_static())
            || !row.into_iter().eq(dims.iter().copied().map(D::from))
        {
            return Err(fail(format!(
                "Scan input {i} {dtype:?} {shape:?} must supply fixed body tensor {ty:?} {dims:?} at each step"
            )));
        }
    }
    let time = time.expect("at least one scan input");
    let mut outputs = Vec::with_capacity(body.outputs().len());
    for (i, &id) in body.outputs().iter().enumerate() {
        let (dtype, shape) = tensor(body, id)?;
        if i < n && tensor(body, body.inputs()[i])? != (dtype, shape) {
            return Err(fail(format!(
                "Scan carry {i} changes dtype or shape, return the same type at every step"
            )));
        }
        if shape.iter().any(|d| !d.is_static()) {
            return Err(fail(format!(
                "Scan body result {i} needs a fixed shape for zero trips"
            )));
        }
        let mut shape: Vec<_> = shape.iter().copied().map(D::from).collect();
        if i >= n {
            let rule = spec.outputs[i - n];
            let rank = shape.len() + 1;
            let axis = rule.resolve(rank).ok_or_else(|| {
                fail(format!(
                    "Scan scan_output_axes[{}]={} is out of range for rank {rank}",
                    i - n,
                    rule.axis()
                ))
            })?;
            shape.insert(axis, time.clone());
        }
        outputs.push((dtype, shape));
    }
    Ok(outputs)
}

pub(super) fn check(g: &Graph, id: NodeId, node: &Node) -> Result<(), String> {
    let body = g
        .subgraph(id, &"body".into())
        .ok_or_else(|| fail("Scan needs an indexed body"))?;
    if node.has_runtime_artifact()
        || node.version.is_some_and(|v| v != 29)
        || !node.overload.is_empty()
        || node
            .inputs()
            .iter()
            .chain(node.outputs())
            .any(Option::is_none)
    {
        return Err(fail(
            "bind every state and sequence slot of standard Scan-29 by position",
        ));
    }
    for (key, v) in &node.attributes {
        match key.as_str() {
            "body" if matches!(v, Attribute::Graph(_)) => {}
            "num_scan_inputs"
            | "scan_input_axes"
            | "scan_input_directions"
            | "scan_output_axes"
            | "scan_output_directions" => {}
            _ => {
                return Err(fail(format!(
                    "remove or correct invalid Scan-29 attribute {key:?}"
                )));
            }
        }
    }
    let spec = ScanSpec::from_node(node).map_err(fail)?;
    let inputs = node
        .input_values()
        .map(|v| tensor(g, v))
        .collect::<Result<Vec<_>, _>>()?;
    let outputs = interface(body, &spec, &inputs)?;
    for (i, (actual, (dtype, shape))) in node.output_values().zip(outputs).enumerate() {
        if tensor(g, actual)? != (dtype, shape.as_slice()) {
            return Err(fail(format!(
                "Scan output {i} must have dtype {dtype:?} and shape {shape:?} from the body and iteration axis"
            )));
        }
    }
    Ok(())
}
