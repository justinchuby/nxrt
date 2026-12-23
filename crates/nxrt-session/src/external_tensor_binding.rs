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

    pub(crate) fn host_ports(&self) -> Option<(Option<&str>, &str)> {
        match self.access {
            Access::Host(Some(output), _) => Some((Some(self.name), output)),
            Access::Host(None, _) => Some((None, self.name)),
            _ => None,
        }
    }

    /// # Safety
    /// The descriptor must stay within this synchronous exclusive loan.
    /// Regional names must identify these same ports on the target executor.
    pub(crate) unsafe fn loan(
        &mut self,
        exec: &crate::executor::Executor,
        regional: Option<(Option<String>, String)>,
    ) -> Result<crate::DeviceIoBinding> {
        let mut spec = self.memory_spec(exec.device_id())?;
        if let Some((input, output)) = regional {
            spec.input_name = input.unwrap_or_default();
            spec.output_name = Some(output);
        }
        // SAFETY: the caller holds the exclusive allocation until completion.
        let mut loan = unsafe { exec.device_binding_from_external_memory(spec) }?;
        if let Access::Host(Some(_), state) = &self.access
            && let Some(owner) = state.retained_host_owner()
        {
            // SAFETY: the descriptor above points into this exact allocation.
            unsafe { loan.retain_scoped_input_owner(owner) };
        }
        Ok(loan)
    }

    fn memory_spec(&mut self, device: nxrt_ir::DeviceId) -> Result<ExternalMemorySpec> {
        Ok(match &mut self.access {
            Access::Read(owner) => {
                ExternalMemorySpec::dense_input(self.name, self.dtype, self.shape, *owner)
            }
            Access::Write(owner) => {
                ExternalMemorySpec::dense_output(self.name, self.dtype, self.shape, *owner)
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
                if let Some(output) = present {
                    ExternalMemorySpec::input(
                        self.name,
                        Some(*output),
                        self.dtype,
                        shape.clone(),
                        shape,
                        ptr,
                        len,
                    )
                } else {
                    ExternalMemorySpec::output(
                        self.name,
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

/// Resolve a direct, exclusive state edge on the executable graph. The
/// position port can have other readers but must reach the writer directly.
pub(crate) fn host_writer<'a>(
    graph: &'a nxrt_ir::Graph,
    input: &str,
    output: &str,
    slot: &str,
) -> Option<&'a nxrt_ir::Node> {
    let external =
        |name: &str| {
            graph.inputs().iter().copied().find(|&id| {
                graph.value(id).name.as_deref() == Some(name) && !graph.is_initializer(id)
            })
        };
    let past = external(input)?;
    let index = external(slot)?;
    let out = graph
        .outputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some(output))?;
    let node = graph.node(graph.value(out).producer()?);
    (matches!(graph.uses(past).as_slice(), [(id, _)] if *id == node.id())
        && node.inputs().contains(&Some(index))
        && !graph.outputs().contains(&past)
        && !graph
            .captured_inputs_by_node()
            .values()
            .any(|ids| ids.contains(&past))
        && crate::plugin_interop::is_plugin_fused_node(node))
    .then_some(node)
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
        match &self.exec {
            crate::session_plan::SessionPlan::Selected(exec)
                if exec.device_id().is_host_accessible() =>
            {
                host_writer(exec.graph(), input, output, slot)
            }
            crate::session_plan::SessionPlan::Selected(_) => None,
            crate::session_plan::SessionPlan::Mixed { execution, .. } => {
                execution.host_alias_writer(input, output, slot)
            }
        }
    }

    /// Execute one eager forward and return transfer statistics in binding order.
    /// Use [`crate::RegionInputs::ScopedHost`] to borrow eligible read-only
    /// inputs alongside writable state on a synchronous Host plan.
    /// The temporary bindings cannot be extracted or retained by the caller.
    /// Mixed plans accept exclusive Host outputs and aliases confined to one
    /// synchronous region. Every bound output must be terminal across regions.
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
        let exec = match self {
            Self::Selected(exec) => exec,
            Self::Mixed { execution, .. } => {
                // SAFETY: same synchronous lifetime and caller alias contract.
                return unsafe { execution.run_external_host(inputs, external, lane) };
            }
        };
        let mut bindings = Vec::with_capacity(external.len());
        for binding in external {
            // SAFETY: external owners stay borrowed for the whole call.
            bindings.push(unsafe { binding.loan(exec, None) }?);
        }
        let outputs = exec.run_with_scoped_device_bindings(inputs, &mut bindings)?;
        let stats = bindings
            .iter()
            .map(|binding| binding.transfer_stats())
            .collect();
        Ok((outputs, stats))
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
