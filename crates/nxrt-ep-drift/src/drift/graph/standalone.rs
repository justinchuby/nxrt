//! Reconcile the all-inputs standalone ABI with compile-time parameters.
//! Keep the typed wire signature intact, including Constant-produced inputs.
use super::*;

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
