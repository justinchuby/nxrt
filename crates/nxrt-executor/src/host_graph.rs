//! Synchronous Host graph kernel calls through a compiled selected runtime.

use std::sync::{Arc, Mutex, MutexGuard};

use nxrt_ep_api::{
    EpError, HostTensorRef, Kernel, KernelSizedOutput, TensorBodyOutputStorage, TensorMut,
    TensorView, resources::KernelExecutionContext,
};
use nxrt_tensor::Tensor;
use smallvec::SmallVec;

/// The selected runtime accepts invocation-scoped loans and completes before returning.
pub trait ScopedHostGraph: Send + 'static {
    fn execute_host_graph(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
    ) -> nxrt_ep_api::Result<Vec<Tensor>>;
    fn execute_host_graph_into(
        &mut self,
        inputs: &[(&str, HostTensorRef<'_>)],
        outputs: &mut [TensorMut<'_>],
    ) -> nxrt_ep_api::Result<()>;
}

pub struct NativeGraphKernel<E> {
    caller_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    execution: Mutex<E>,
    inputs: Vec<(String, usize)>,
    input_slots: usize,
    output_slots: usize,
    output_storage: TensorBodyOutputStorage,
}
impl<E: ScopedHostGraph> NativeGraphKernel<E> {
    pub fn new(
        execution: E,
        caller_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
        inputs: Vec<(String, usize)>,
        input_slots: usize,
        output_slots: usize,
        output_storage: TensorBodyOutputStorage,
    ) -> nxrt_ep_api::Result<Self> {
        if let Some((name, slot)) = inputs.iter().find(|(_, slot)| *slot >= input_slots) {
            return Err(EpError::KernelFailed(format!(
                "native graph input '{name}' refers to slot {slot} outside its {input_slots}-slot boundary; use the complete lowered graph boundary"
            )));
        }
        Ok(Self {
            execution: Mutex::new(execution),
            caller_resources,
            inputs,
            input_slots,
            output_slots,
            output_storage,
        })
    }

    fn lock_execution(&self) -> nxrt_ep_api::Result<MutexGuard<'_, E>> {
        self.execution.lock().map_err(|_| EpError::KernelFailed("native graph execution was poisoned by an earlier panic; rebuild the session before executing it again".into()))
    }

    /// Inspect the installed executor without acquiring mutable access.
    #[doc(hidden)]
    pub fn inspect_execution(&self) -> nxrt_ep_api::Result<impl std::ops::Deref<Target = E> + '_> {
        self.lock_execution()
    }
    fn scoped_inputs<'a>(
        &'a self,
        values: &'a [TensorView<'_>],
        output_slots: usize,
    ) -> nxrt_ep_api::Result<SmallVec<[(&'a str, HostTensorRef<'a>); 8]>> {
        if values.len() != self.input_slots || output_slots != self.output_slots {
            return Err(EpError::KernelFailed(format!(
                "native graph expected {} input and {} output slots, got {} and {}; preserve the compiled ONNX boundary",
                self.input_slots,
                self.output_slots,
                values.len(),
                output_slots
            )));
        }
        let mut inputs: SmallVec<[(&str, HostTensorRef<'_>); 8]> = SmallVec::new();
        for (name, slot) in &self.inputs {
            let value = &values[*slot];
            if !value.device.is_host_accessible() || !value.is_contiguous() {
                return Err(EpError::KernelFailed(format!(
                    "native graph input '{name}' requires a contiguous host tensor; materialize its declared layout before dispatch"
                )));
            }
            let length = value.checked_byte_size().filter(|&bytes| bytes <= isize::MAX as usize).ok_or_else(|| EpError::KernelFailed(format!("native graph input '{name}' has unaddressable {:?} shape {:?}; provide valid fixed-width host geometry", value.dtype, value.shape)))?;
            let pointer = value.data_ptr::<u8>();
            if pointer.is_null() && length != 0 {
                return Err(EpError::KernelFailed(format!(
                    "native graph input '{name}' has a null pointer for {length} bytes; supply live input backing"
                )));
            }
            // SAFETY: Kernel's input contract supplies the validated live extent
            // for this call. The view and source backing stay borrowed through
            // run_scoped_host_inputs, including error and unwind cleanup.
            let bytes = if length == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(pointer, length) }
            };
            inputs.push((
                name,
                HostTensorRef::new(value.dtype, value.shape, bytes)
                    .and_then(|input| match value.retained_backing() {
                        Some(owner) => input.with_retained_backing(owner),
                        None => Ok(input),
                    })
                    .map_err(|error| {
                        EpError::KernelFailed(format!("native graph input '{name}': {error}"))
                    })?,
            ));
        }
        Ok(inputs)
    }

    fn check_resources(&self, context: &KernelExecutionContext<'_>) -> nxrt_ep_api::Result<()> {
        match (self.caller_resources.as_deref(), context.resources()) {
            (None, None) => Ok(()),
            (Some(prepared), Some(actual)) if std::ptr::eq(prepared, actual) => Ok(()),
            _ => Err(EpError::KernelFailed("native graph resource envelope differs from its compilation configuration; compile the complete nested graph with the enclosing session's prepared resources".into())),
        }
    }
}

impl<E: ScopedHostGraph> Kernel for NativeGraphKernel<E> {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> nxrt_ep_api::Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<()> {
        if self.has_kernel_sized_outputs() {
            return Err(EpError::KernelFailed("native graph requires kernel-sized output dispatch; invoke execute_kernel_sized with actual Host input geometry".into()));
        }
        self.check_resources(&context)?;
        let inputs = self.scoped_inputs(inputs, outputs.len())?;
        self.lock_execution()?
            .execute_host_graph_into(&inputs, outputs)
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        self.output_storage == TensorBodyOutputStorage::KernelOwned
    }

    fn execute_kernel_sized(
        &self,
        values: &[TensorView],
        requested: &[bool],
        context: KernelExecutionContext<'_>,
    ) -> nxrt_ep_api::Result<Vec<Option<KernelSizedOutput>>> {
        if !self.has_kernel_sized_outputs() {
            return Err(EpError::KernelFailed("native graph requires caller-provided output storage; bind all compiled Host outputs".into()));
        }
        self.check_resources(&context)?;
        let inputs = self.scoped_inputs(values, requested.len())?;
        let outputs = self.lock_execution()?.execute_host_graph(&inputs)?;
        if outputs.len() != requested.len() {
            return Err(EpError::KernelFailed(
                "native graph output arity changed; preserve graph output slots during compilation"
                    .into(),
            ));
        }
        outputs
            .into_iter()
            .zip(requested)
            .enumerate()
            .map(|(slot, (tensor, &present))| {
                if !present {
                    return Ok(None);
                }
                let shape = tensor.shape.clone();
                let dtype = tensor.dtype;
                let bytes = tensor.into_host_output_bytes().map_err(|error| {
                    EpError::KernelFailed(format!(
                        "native graph output slot {slot} ({dtype:?}, shape {shape:?}) cannot retain Host bytes: {error}"
                    ))
                })?;
                Ok(Some(KernelSizedOutput { shape, dtype, bytes }))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::DataType;
    use std::collections::VecDeque;

    struct Outputs(VecDeque<Tensor>);

    impl ScopedHostGraph for Outputs {
        fn execute_host_graph(
            &mut self,
            _: &[(&str, HostTensorRef<'_>)],
        ) -> nxrt_ep_api::Result<Vec<Tensor>> {
            Ok(vec![self.0.pop_front().expect("test output")])
        }

        fn execute_host_graph_into(
            &mut self,
            _: &[(&str, HostTensorRef<'_>)],
            _: &mut [TensorMut<'_>],
        ) -> nxrt_ep_api::Result<()> {
            unreachable!("the fixture returns only kernel-owned outputs")
        }
    }

    #[test]
    fn invalid_requested_output_does_not_poison_the_host_graph() {
        let invalid = || Tensor::from_strings(vec![1], vec!["not Host bytes".into()]).unwrap();
        let valid = Tensor::from_raw(DataType::Uint8, vec![2], &[3, 5]).unwrap();
        let original = valid.device_ptr();
        let graph = NativeGraphKernel::new(
            Outputs(VecDeque::from([invalid(), valid, invalid()])),
            None,
            vec![],
            0,
            1,
            TensorBodyOutputStorage::KernelOwned,
        )
        .unwrap();
        let execute = |requested| {
            graph.execute_kernel_sized(
                &[],
                &[requested],
                nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
            )
        };
        let error = execute(true).unwrap_err().to_string();
        assert!(
            error.contains("output slot 0") && error.contains("string storage"),
            "{error}"
        );
        let output = execute(true).unwrap().pop().flatten().unwrap();
        assert_eq!(output.bytes.as_ref(), &[3, 5]);
        assert_eq!(output.bytes.as_ref().as_ptr().cast(), original);
        assert!(execute(false).unwrap()[0].is_none());
    }
}
