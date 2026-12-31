//! Reconcile the all-inputs standalone ABI with compile-time parameters.
//! Keep the typed wire signature intact, including Constant-produced inputs.
use super::*;

pub(super) fn positional_reads(graph: &Graph, node: &Node) -> bool {
    matches!(
        fixed::select(graph, node),
        Some(fixed::Kernel::KvPair(_) | fixed::Kernel::Qkv(_) | fixed::Kernel::Mixed(_))
    )
}

/// Graph extraction takes each source value once. The standalone ABI
/// instead binds every argument by slot. Give subsequent reads their own
/// formal value so a later invocation cannot silently reuse the first port.
pub(super) fn isolate_call(graph: &Graph, node: &Node) -> Result<Graph> {
    let mut inputs = Vec::with_capacity(node.inputs().len());
    for id in node.input_values() {
        if !inputs.contains(&id) {
            inputs.push(id);
        }
    }
    let outputs = node.output_values().collect::<Vec<_>>();
    let mut region = graph
        .isolate_region(&[node.id()], &inputs, &outputs)
        .map_err(|e| invalid(format!("isolate Drift operation {}: {e}", node.name)))?;
    region.clear_initializers();
    if inputs.len() != node.input_values().count() {
        if !positional_reads(graph, node) || node.inputs().iter().any(Option::is_none) {
            return Err(invalid("unsupported repeated Drift input"));
        }
        inputs.clear();
        for (slot, id) in node.input_values().enumerate() {
            if inputs.contains(&id) {
                let original = graph.value(id);
                let port = region.create_value(original.dtype(), original.shape().to_vec());
                region.value_mut(port).set_layout(original.layout.clone());
                region
                    .value_mut(port)
                    .set_declared_type(original.declared_type.clone());
                region.replace_input(node.id(), slot, Some(port));
                inputs.push(port);
            } else {
                inputs.push(id);
            }
        }
        region.set_inputs(inputs);
        region
            .validate()
            .map_err(|e| invalid(format!("invalid positional Drift call: {e:?}")))?;
    }
    Ok(region)
}

pub(super) fn prepare_call(
    api: Api,
    graph: &Graph,
    node: &Node,
    mut region: Graph,
) -> Result<Box<dyn Kernel>> {
    let live = match fixed::select(graph, node) {
        Some(fixed::Kernel::SumSquares(_)) => 1,
        Some(fixed::Kernel::Permuted(_)) => 2,
        _ => return prepare(api, &region),
    };
    // Only the trailing immutable INT64 vectors are baked in. Weights and
    // activations remain positional runtime inputs, even for initializers.
    let mut parameters = Vec::new();
    region.set_inputs(region.inputs()[..live].to_vec());
    for slot in live..node.inputs().len() {
        let Some(id) = node.inputs()[slot] else {
            // The typed decoder permits only the trailing optional flat target.
            parameters.push(None);
            continue;
        };
        let values = constant_i64(graph, node, slot)?;
        let tensor = nxrt_ir::TensorData::from_raw(
            DataType::Int64,
            vec![values.len()],
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        );
        region.set_initializer(id, WeightRef::Inline(tensor.into()));
        parameters.push(Some(values));
    }
    Ok(Box::new(Parameterized {
        inner: prepare(api, &region)?,
        live,
        parameters,
    }))
}

struct Parameterized {
    inner: Box<dyn Kernel>,
    live: usize,
    parameters: Vec<Option<Vec<i64>>>,
}

impl Parameterized {
    fn split<'a, T>(&self, inputs: &'a [T]) -> Result<(&'a [T], &'a [T])> {
        if inputs.len() != self.live + self.parameters.len() {
            return Err(invalid("Drift standalone input count changed"));
        }
        Ok(inputs.split_at(self.live))
    }
}

impl Kernel for Parameterized {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.inner.supports_metadata_output_shapes()
    }
    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let (data, params) = self.split(inputs)?;
        for (input, expected) in params.iter().zip(&self.parameters) {
            let Some(expected) = expected else {
                if input.present {
                    return Err(invalid("Drift omitted parameter became present"));
                }
                continue;
            };
            if !input.present || input.dtype != DataType::Int64 || input.shape != [expected.len()] {
                return Err(invalid("Drift standalone parameter metadata changed"));
            }
        }
        self.inner.resolve_output_shapes(data)
    }
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.inner
            .set_constant_inputs(&constants[..self.live.min(constants.len())]);
    }
    fn mapped_input_slots(&self) -> &[usize] {
        self.inner.mapped_input_slots()
    }
    fn uses_workspace(&self) -> bool {
        false
    }
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView<'_>],
        outputs: &mut [TensorMut<'_>],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        let (data, params) = self.split(inputs)?;
        // The caller can rebind positional arguments between runs. Never
        // dispatch a stale specialization or touch outputs on a mismatch.
        for (input, expected) in params.iter().zip(&self.parameters) {
            let Some(expected) = expected else {
                if !input.is_absent() {
                    return Err(invalid("Drift omitted parameter became present"));
                }
                continue;
            };
            if input.is_absent()
                || input.dtype != DataType::Int64
                || input.shape != [expected.len()]
                || !input.is_contiguous()
                || nxrt_ep_api::tensor::host::to_dense_i64(input)? != *expected
            {
                return Err(invalid("Drift standalone immutable parameter changed"));
            }
        }
        self.inner.execute_in_context(data, outputs, context)
    }
}
