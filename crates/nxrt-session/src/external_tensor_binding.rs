//! Borrowed dense device tensor bindings for synchronous Session execution.

use nxrt_ep_api::ExternalDeviceAllocation;
use nxrt_ir::DataType;

use crate::{DeviceBindingOutputs, DeviceBindingTransferStats};
use crate::{ExternalMemorySpec, InferenceSession, Result, Tensor};

enum Access<'a> {
    Read(&'a dyn ExternalDeviceAllocation),
    Write(&'a mut dyn ExternalDeviceAllocation),
    Host(Option<&'a str>, &'a mut Tensor),
}

/// Loan a caller-owned tensor to one synchronous execution.
pub struct ExternalTensorBinding<'a> {
    name: &'a str,
    dtype: DataType,
    shape: &'a [usize],
    access: Access<'a>,
}

impl<'a> ExternalTensorBinding<'a> {
    pub fn input(
        name: &'a str,
        dtype: DataType,
        shape: &'a [usize],
        allocation: &'a dyn ExternalDeviceAllocation,
    ) -> Self {
        Self {
            name,
            dtype,
            shape,
            access: Access::Read(allocation),
        }
    }

    pub fn output(
        name: &'a str,
        dtype: DataType,
        shape: &'a [usize],
        allocation: &'a mut dyn ExternalDeviceAllocation,
    ) -> Self {
        Self {
            name,
            dtype,
            shape,
            access: Access::Write(allocation),
        }
    }

    /// Bind an exclusively owned Host tensor as both input and output.
    /// The graph must allow aliasing; failed execution can modify its bytes.
    pub fn alias_host(past: &'a str, present: &'a str, state: &'a mut Tensor) -> Self {
        Self {
            name: past,
            dtype: state.dtype,
            shape: &[],
            access: Access::Host(Some(present), state),
        }
    }

    /// Publish into an exclusively owned contiguous Host tensor. A failed
    /// run may leave partial writes. The owner must discard that result.
    pub fn output_host(name: &'a str, state: &'a mut Tensor) -> Self {
        Self {
            name,
            dtype: state.dtype,
            shape: &[],
            access: Access::Host(None, state),
        }
    }

    pub fn name(&self) -> &str {
        self.name
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        match &self.access {
            Access::Host(_, state) => &state.shape,
            _ => self.shape,
        }
    }

    pub fn is_output(&self) -> bool {
        matches!(self.access, Access::Write(_) | Access::Host(None, _))
    }

    fn permits_host_access(&self) -> bool {
        match &self.access {
            Access::Read(owner) => owner.is_host_accessible(),
            Access::Write(owner) => owner.is_host_accessible(),
            Access::Host(..) => true,
        }
    }

    pub(crate) fn ports(&self) -> (Option<&str>, Option<&str>) {
        match &self.access {
            Access::Read(_) => (Some(self.name), None),
            Access::Write(_) | Access::Host(None, _) => (None, Some(self.name)),
            Access::Host(Some(output), _) => (Some(self.name), Some(output)),
        }
    }

    /// # Safety
    /// The descriptor must stay within this synchronous exclusive loan.
    /// Regional names must identify these same ports on the target executor.
    pub(crate) unsafe fn loan(
        &mut self,
        exec: &crate::executor::Executor,
        regional: Option<(Option<&str>, Option<&str>)>,
    ) -> Result<crate::DeviceIoBinding> {
        let spec = self.memory_spec(exec.device_id(), regional)?;
        // SAFETY: the caller holds the exclusive allocation until completion.
        let mut loan = unsafe { exec.device_binding_from_external_memory(spec) }?;
        if let Access::Host(Some(_), state) = &self.access
            && let Some(owner) = state.retained_host_owner()
        {
            // SAFETY: the descriptor above points into this exact allocation.
            unsafe { loan.retain_scoped_input_owner(owner) };
        }
        loan.require_usable()?;
        Ok(loan)
    }

    fn memory_spec(
        &mut self,
        device: nxrt_ir::DeviceId,
        regional: Option<(Option<&str>, Option<&str>)>,
    ) -> Result<ExternalMemorySpec> {
        let (input, output) = regional.unwrap_or_default();
        let input = input.unwrap_or(self.name);
        let destination = output.unwrap_or(self.name);
        Ok(match &mut self.access {
            Access::Read(owner) => {
                ExternalMemorySpec::dense_input(input, self.dtype, self.shape, *owner)
            }
            Access::Write(owner) => {
                ExternalMemorySpec::dense_output(destination, self.dtype, self.shape, *owner)
            }
            Access::Host(present, state) => {
                if state.device() != device || !state.layout.is_contiguous(&state.shape) {
                    return Err(crate::SessionError::Internal(format!(
                        "state '{}' must be contiguous and allocated on the session device",
                        self.name
                    )));
                }
                let shape = state.shape.clone();
                let bytes = state.unique_host_bytes_mut()?;
                let ptr = bytes.as_mut_ptr().cast();
                let len = bytes.len();
                if let Some(present) = present {
                    ExternalMemorySpec::input(
                        input,
                        Some(output.unwrap_or(*present)),
                        self.dtype,
                        shape.clone(),
                        shape,
                        ptr,
                        len,
                    )
                } else {
                    ExternalMemorySpec::output(
                        destination,
                        self.dtype,
                        shape.clone(),
                        shape,
                        ptr,
                        len,
                    )
                }
            }
        })
    }
}

impl InferenceSession {
    /// Find the compiled Host writer for a cold range query. Pass the original
    /// session names to the plugin. Routing alone does not authorize mutation.
    pub fn host_alias_writer(
        &self,
        input: &str,
        output: &str,
        slot: &str,
    ) -> Option<&nxrt_ir::Node> {
        Some(self.exec.host_writer(input, output, slot)?.node())
    }

    /// Execute one eager forward and return transfer statistics in binding order.
    /// Use [`crate::RegionInputs::ScopedHost`] to borrow eligible read-only
    /// inputs alongside writable state on a synchronous Host plan.
    /// The temporary bindings cannot be extracted or retained by the caller.
    /// Every Host port requires an allocation certifying Host access or an
    /// exclusive Host tensor. A direct private Device port keeps its own
    /// allocation contract. In a mixed plan each input or alias must be
    /// confined to one synchronous Host region. Every bound output must be
    /// terminal across regions.
    /// With Device submissions use ordinary tensor or Host feeds. Host
    /// bindings never enter a Device submission. A later failure can leave
    /// earlier writes visible, so publish separate next-state buffers only
    /// after the whole run succeeds.
    ///
    /// # Safety
    /// Each allocation must belong to this Session's selected device and context,
    /// meet its alignment requirements, and have the requested read/write access.
    /// Aliasing must be valid for every path of the actual compiled writer.
    /// A caller relying on bounded writes must verify that exact declaration.
    /// The provider must complete all accesses through these bindings before
    /// returning, including on error or unwind. A registered Host alias may
    /// retain outstanding read-only work if the provider quarantines the
    /// original owner before returning. No write may remain outstanding.
    pub unsafe fn run_with_external_tensor_bindings(
        &mut self,
        inputs: crate::RegionInputs<'_>,
        external: &mut [ExternalTensorBinding<'_>],
    ) -> Result<(DeviceBindingOutputs, Vec<DeviceBindingTransferStats>)> {
        // SAFETY: the caller keeps the owners borrowed through completion.
        unsafe { self.exec.run_external(inputs, external, None) }
    }
}

/// Finish one region's invocation loans in caller order. Draining preserves
/// the routed plan's capacity and keeps unwinding loans on ordinary cleanup.
///
/// # Safety
/// Every use of every descriptor must have completed synchronously.
pub(crate) unsafe fn retire_external_loans(
    loans: &mut Vec<crate::DeviceIoBinding>,
    order: impl ExactSizeIterator<Item = usize>,
    stats: &mut [DeviceBindingTransferStats],
) -> Result<()> {
    assert_eq!(order.len(), loans.len());
    for (index, loan) in order.zip(loans.drain(..)) {
        // SAFETY: the caller established completion for the whole region.
        stats[index] = unsafe { loan.retire_completed_loan() }?;
    }
    Ok(())
}

impl crate::session_plan::SessionPlan {
    /// # Safety
    /// The caller must meet the lifetime and alias contract of
    /// InferenceSession::run_with_external_tensor_bindings.
    pub(crate) unsafe fn run_external(
        &mut self,
        inputs: crate::RegionInputs<'_>,
        external: &mut [ExternalTensorBinding<'_>],
        lane: Option<&mut crate::hetero::DeviceLane>,
    ) -> Result<(DeviceBindingOutputs, Vec<DeviceBindingTransferStats>)> {
        // Routed loans are confined to Host readers and terminal Host writers.
        // A direct executor can instead bind private Device storage. Check the
        // whole set before requesting even the first allocation's address.
        if self
            .single()
            .is_none_or(|exec| exec.device_id().is_host_accessible())
            && let Some(binding) = external
                .iter()
                .find(|binding| !binding.permits_host_access())
        {
            return Err(crate::SessionError::UnsupportedModel {
                reason: format!(
                    "external port '{}' requires certified Host access. Use a CPU-accessible allocation or supply an ordinary tensor",
                    binding.name()
                ),
            });
        }
        if let Some((routes, native)) = self.routed_mut() {
            // SAFETY: same synchronous lifetime and caller alias contract.
            return unsafe { routes.run_external_host(native, inputs, external, lane) };
        }
        self.run_identity("external tensor binding", |exec| {
            let mut bindings = Vec::with_capacity(external.len());
            for binding in external {
                // SAFETY: external owners stay borrowed for the whole call.
                bindings.push(unsafe { binding.loan(exec, None) }?);
            }
            let outputs = exec.run_with_scoped_device_bindings(inputs, &mut bindings)?;
            let mut stats = vec![DeviceBindingTransferStats::default(); bindings.len()];
            // SAFETY: scoped execution synchronizes even with all outputs bound.
            unsafe { retire_external_loans(&mut bindings, 0..stats.len(), &mut stats) }?;
            Ok((outputs, stats))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Dim, Graph, Node, NodeId};

    #[test]
    fn aliased_host_output_is_seeded_after_the_live_input_is_read() -> Result<()> {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let [past, present, observed] = ["past", "present", "observed"]
            .map(|name| graph.create_named_value(name, DataType::Int64, vec![Dim::Static(2)]));
        graph.add_input(past);
        graph.add_output(present);
        graph.add_output(observed);
        graph.set_initializer(
            present,
            nxrt_ir::WeightRef::Inline(std::sync::Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [3_i64, 8].into_iter().flat_map(i64::to_le_bytes).collect(),
            ))),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Neg",
            vec![Some(past)],
            vec![observed],
        ));
        let mut session = InferenceSession::builder()
            .model_graph(
                graph,
                std::sync::Arc::new(nxrt_loader::WeightStore::default()),
            )
            .build()?;
        let mut state = Tensor::from_i64(&[2], &[47, -9])?;
        let alias = ExternalTensorBinding::alias_host("past", "present", &mut state);
        // SAFETY: this exclusive Host tensor stays live through the synchronous
        // CPU call, which reads past before updating the aliased present port.
        let (outputs, _) = unsafe {
            session
                .run_with_external_tensor_bindings(crate::RegionInputs::Tensors(&[]), &mut [alias])
        }?;
        assert!(outputs[0].is_none());
        assert_eq!(outputs[1].as_ref().unwrap().to_vec_i64(), [-47, 9]);
        assert_eq!(state.to_vec_i64(), [3, 8]);
        Ok(())
    }

    #[test]
    fn output_host_reuses_distinct_storage_and_checks_geometry() -> Result<()> {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let [x, y] = ["x", "y"]
            .map(|name| graph.create_named_value(name, DataType::Float32, vec![Dim::Static(2)]));
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(x)], vec![y]));
        let mut session = InferenceSession::builder()
            .model_graph(
                graph,
                std::sync::Arc::new(nxrt_loader::WeightStore::default()),
            )
            .build()?;
        let mut run = |input: &Tensor, output: &mut Tensor| {
            let binding = ExternalTensorBinding::output_host("y", output);
            assert!(binding.is_output());
            // SAFETY: exclusive Host output of a synchronous CPU graph.
            unsafe {
                session.run_with_external_tensor_bindings(
                    crate::RegionInputs::Tensors(&[("x", input)]),
                    &mut [binding],
                )
            }
        };
        let mut past = Tensor::from_f32(&[2], &[1., -2.])?;
        let mut next = Tensor::from_f32(&[2], &[99., 99.])?;
        let addr = past.as_bytes().as_ptr();
        let (out, stats) = run(&past, &mut next)?;
        assert!(out[0].is_none());
        assert_eq!(stats[0].host_upload_bytes + stats[0].host_download_bytes, 0);
        assert_eq!(
            past.as_bytes(),
            Tensor::from_f32(&[2], &[1., -2.])?.as_bytes()
        );
        run(&next, &mut past)?;
        assert_eq!(past.as_bytes().as_ptr(), addr);
        assert_eq!(
            past.as_bytes(),
            Tensor::from_f32(&[2], &[4., -8.])?.as_bytes()
        );
        let mut short = Tensor::from_f32(&[1], &[7.])?;
        assert!(run(&past, &mut short).is_err());
        Ok(())
    }
}
