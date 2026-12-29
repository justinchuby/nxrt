use super::*;
use nxrt_ir::{Dim, SymbolId};

fn bind_input_shape(
    symbols: &mut HashMap<SymbolId, usize>,
    dims: &[Dim],
    actual: &[usize],
) -> bool {
    dims.len() == actual.len()
        && dims.iter().zip(actual).all(|(dim, &n)| match dim {
            Dim::Static(size) => *size == n,
            Dim::Symbolic(key) => *symbols.entry(*key).or_insert(n) == n,
        })
}

fn output_shape(dims: &[Dim], symbols: &HashMap<SymbolId, usize>) -> Option<Vec<usize>> {
    dims.iter()
        .map(|dim| match dim {
            Dim::Static(size) => Some(*size),
            Dim::Symbolic(key) => symbols.get(key).copied(),
        })
        .collect()
}

/// Supply fresh, discardable output loans only when the input symbols
/// determine their exact shape. Leave data-dependent outputs to the session.
pub(super) fn run_borrowed_outputs(
    component: &str,
    native: &mut NativeComponent,
    inputs: &[(&str, nxrt_session::HostTensorRef<'_>)],
    scope: Option<&crate::ProcessorAllocationScope>,
) -> anyhow::Result<Vec<Tensor>> {
    let session = &mut native.session;
    let (Some(allocator), Some(scope)) = (&native.shared_output_allocator, scope) else {
        return Ok(session.run_scoped_host_inputs(inputs)?);
    };
    let mut symbols = HashMap::new();
    for (name, tensor) in inputs {
        let Some(input) = session.inputs().iter().find(|i| i.name == *name) else {
            return Ok(session.run_scoped_host_inputs(inputs)?);
        };
        if input.dtype != tensor.dtype()
            || !bind_input_shape(&mut symbols, &input.shape, tensor.shape())
        {
            return Ok(session.run_scoped_host_inputs(inputs)?);
        }
    }
    // A sole compiled plugin owns all produced outputs. Its private port
    // order and node IDs need not agree with the public graph.
    let whole_plugin = session.whole_native_graph().is_some_and(|program| {
        program.num_nodes() == 1
            && program
                .nodes()
                .values()
                .any(nxrt_session::plugin_interop::is_plugin_fused_node)
    });
    let mut owners = Vec::new();
    for (slot, out) in session.outputs().iter().enumerate() {
        let graph = session.graph();
        let Some(&id) = graph.outputs().get(slot) else {
            continue;
        };
        let value = graph.value(id);
        if value.name.as_deref() != Some(out.name.as_str()) || value.tensor_shape().is_none() {
            continue;
        }
        if !allocator.supports_dtype(out.dtype)
            || !value.producer().is_some_and(|id| {
                whole_plugin || nxrt_session::plugin_interop::is_plugin_fused_node(graph.node(id))
            })
        {
            continue;
        }
        let Some(shape) = output_shape(&out.shape, &symbols) else {
            continue;
        };
        let Some(bytes) = nxrt_ir::checked_expected_bytes(out.dtype, &shape).filter(|&b| b > 0)
        else {
            continue;
        };
        let funding = scope
            .reserve_external(
                u64::try_from(bytes)?,
                crate::ProcessorAllocationRole::Output,
            )
            .with_context(|| {
                format!(
                    "admit shared workflow component '{component}' output '{}' ({bytes} bytes)",
                    out.name
                )
            })?;
        let buffer = allocator.allocate(out.dtype, &shape).with_context(|| {
            format!(
                "allocate shared workflow component '{component}' output '{}' {shape:?}",
                out.name
            )
        })?;
        owners.push((slot, out.dtype, shape, buffer, funding));
    }
    if owners.is_empty() {
        return Ok(session.run_scoped_host_inputs(inputs)?);
    }
    let mut bindings = Vec::new();
    for (slot, dtype, shape, buffer, _) in &mut owners {
        let spec = nxrt_session::ExternalMemorySpec::dense_output(
            &native.output_names[*slot],
            *dtype,
            shape,
            buffer,
        );
        // SAFETY: each fresh allocation has a unique writer and its owner
        // outlives the synchronous call and the temporary binding.
        bindings.push(unsafe { session.device_binding_from_external_memory(spec) }?);
    }
    let mut outputs = session.run_host_inputs_with_device_bindings(inputs, &mut bindings)?;
    drop(bindings);
    for (slot, dtype, shape, buffer, funding) in owners {
        anyhow::ensure!(
            matches!(outputs.get(slot), Some(None)),
            "shared workflow output '{}' was not written into its binding",
            native.output_names[slot]
        );
        // SAFETY: successful synchronous execution filled the entire dense
        // host-accessible allocation. Transfer ownership and funding together.
        let tensor = unsafe {
            native
                .host_allocator
                .adopt_plugin_output(dtype, shape, buffer, funding)
        }?;
        #[cfg(test)]
        observe_host_tensor(
            "shared-output",
            component,
            &native.output_names[slot],
            &tensor,
        );
        outputs[slot] = Some(tensor);
    }
    outputs
        .into_iter()
        .enumerate()
        .map(|(slot, v)| v.with_context(|| format!("missing unbound workflow output {slot}")))
        .collect()
}

#[test]
fn only_input_bound_output_dimensions_are_eligible() {
    let batch = Dim::Symbolic(SymbolId(0));
    let time = Dim::Symbolic(SymbolId(1));
    let mut symbols = HashMap::new();
    assert!(bind_input_shape(
        &mut symbols,
        &[batch, Dim::Static(7)],
        &[2, 7]
    ));
    assert_eq!(
        output_shape(&[batch, Dim::Static(4), batch], &symbols),
        Some(vec![2, 4, 2])
    );
    assert_eq!(output_shape(&[batch, time], &symbols), None);
    assert!(!bind_input_shape(&mut symbols, &[batch], &[3]));
    assert!(!bind_input_shape(&mut symbols, &[batch], &[2, 7]));
    assert!(!bind_input_shape(&mut symbols, &[Dim::Static(7)], &[3]));
    assert!(bind_input_shape(&mut symbols, &[time], &[0]));
    assert_eq!(output_shape(&[batch, time], &symbols), Some(vec![2, 0]));
}
