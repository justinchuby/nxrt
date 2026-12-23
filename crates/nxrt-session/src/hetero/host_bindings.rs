//! Routing for invocation-owned Host buffers. The session stores only port
//! identities. Addresses and owners live in one synchronous invocation.
use super::*;
use crate::{DeviceBindingOutputs, DeviceBindingTransferStats, ExternalTensorBinding};

#[derive(Default)]
pub(super) struct BoundaryPorts {
    inputs: HashMap<String, (ValueId, usize)>,
    outputs: HashMap<String, (ValueId, usize)>,
}

impl BoundaryPorts {
    fn index(graph: &Graph, parts: &[PartitionExecutor]) -> Self {
        let mut ports = Self::default();
        let mut shared = HashSet::new();
        let mut consumed = HashSet::new();
        for (index, part) in parts.iter().enumerate() {
            for feed in &part.input_feeds {
                let value = graph.value(feed.value);
                consumed.insert(feed.value);
                if matches!(feed.source, InputSource::External)
                    && !value.is_graph_output()
                    && !graph.is_initializer(feed.value)
                    && let Some(name) = &value.name
                    && ports
                        .inputs
                        .insert(name.clone(), (feed.value, index))
                        .is_some()
                {
                    shared.insert(feed.value);
                }
            }
            for &id in &part.output_values {
                let value = graph.value(id);
                if value.is_graph_output()
                    && let Some(name) = &value.name
                {
                    ports.outputs.insert(name.clone(), (id, index));
                }
            }
        }
        ports.inputs.retain(|_, (id, _)| !shared.contains(id));
        ports.outputs.retain(|_, (id, _)| !consumed.contains(id));
        ports
    }

    pub(super) fn route(
        &self,
        input: Option<&str>,
        output: &str,
    ) -> Result<(usize, Option<ValueId>, ValueId)> {
        let &(out, writer) = self.outputs.get(output).ok_or_else(|| {
            unsupported(format!(
                "output '{output}' must be a produced graph output with no other consuming region"
            ))
        })?;
        let past = match input {
            None => None,
            Some(name) => match self.inputs.get(name) {
                Some(&(id, reader)) if reader == writer => Some(id),
                _ => {
                    return Err(unsupported(format!(
                        "input '{name}' must be read exclusively by the region writing '{output}' and cannot also be returned"
                    )));
                }
            },
        };
        Ok((writer, past, out))
    }
}

fn unsupported(reason: String) -> SessionError {
    SessionError::UnsupportedModel {
        reason: format!(
            "mixed region binding rejected: {reason}; supply distinct ordinary tensors or use a single compatible region"
        ),
    }
}

#[derive(Default)]
pub(super) struct RegionBindings {
    pub(super) inputs: HashSet<ValueId>,
    pub(super) outputs: HashSet<ValueId>,
    pub(super) loans: Vec<DeviceIoBinding>,
    order: Vec<usize>,
}

#[derive(Default)]
pub(super) struct HostBindings {
    pub(super) regions: HashMap<usize, RegionBindings>,
    pub(super) bound: HashSet<ValueId>,
}

impl RegionRouting {
    pub(super) fn require_host_schedule(&self, native: &[Executor]) -> Result<()> {
        if self.first_device.is_some()
            || native
                .iter()
                .any(|region| !region.device_id().is_host_accessible())
        {
            return Err(crate::executor::scoped_host_graph_error().into());
        }
        Ok(())
    }

    pub(super) fn boundary_ports(&self) -> &BoundaryPorts {
        self.boundary_ports
            .get_or_init(|| BoundaryPorts::index(&self.graph, &self.partitions))
    }

    fn host_writer<'a>(&self, native: &'a [Executor], region: usize) -> Option<&'a Executor> {
        let PartitionRunner::Native(index) = self.partitions[region].runner else {
            return None;
        };
        let child = &native[index.0];
        child.device_id().is_host_accessible().then_some(child)
    }

    pub(crate) fn host_alias_writer<'a>(
        &self,
        native: &'a [Executor],
        input: &str,
        output: &str,
        slot: &str,
    ) -> Option<&'a nxrt_ir::Node> {
        let (region, Some(past), out) = self.boundary_ports().route(Some(input), output).ok()?
        else {
            return None;
        };
        let part = &self.partitions[region];
        // Only a source offer was compiled against the original port names.
        // Extracted subgraphs can have a different plugin namespace.
        let PartitionExecution::CompiledHost(_) = part.partition.execution else {
            return None;
        };
        let child = self.host_writer(native, region)?;
        let data = part.input_feeds.iter().find(|feed| feed.value == past)?;
        let index = part.input_feeds.iter().find(|feed| {
            matches!(feed.source, InputSource::External)
                && !self.graph.is_initializer(feed.value)
                && self.graph.value(feed.value).name.as_deref() == Some(slot)
        })?;
        crate::external_tensor_binding::host_writer(
            child.graph(),
            &data.name,
            &subgraph_value_name(out),
            &index.name,
        )
    }

    /// # Safety
    /// Same exclusive lifetime, alias legality and completion requirements as
    /// InferenceSession::run_with_external_tensor_bindings.
    pub(crate) unsafe fn run_external_host(
        &mut self,
        native: &mut [Executor],
        inputs: RegionInputs<'_>,
        external: &mut [ExternalTensorBinding<'_>],
        lane: Option<&mut DeviceLane>,
    ) -> Result<(DeviceBindingOutputs, Vec<DeviceBindingTransferStats>)> {
        if matches!(inputs, RegionInputs::ScopedHost(_)) {
            self.require_host_schedule(native)?;
        }
        let mut plan = HostBindings::default();
        let mut past = HashSet::new();
        let ports = self.boundary_ports();
        for (index, binding) in external.iter_mut().enumerate() {
            let (input, output) = binding.host_ports().ok_or_else(|| {
                unsupported(format!(
                    "'{}' requires an exclusive Host tensor for mixed execution",
                    binding.name()
                ))
            })?;
            let (region, input, out) = ports.route(input, output)?;
            if !plan.bound.insert(out) || input.is_some_and(|id| !past.insert(id)) {
                return Err(unsupported(format!(
                    "duplicate binding for '{}' or '{output}'",
                    binding.name()
                )));
            }
            for id in input.into_iter().chain([out]) {
                let port = self.graph.value(id);
                if port.dtype().bit_size() == 0
                    || port.dtype() != binding.dtype()
                    || as_static_shape(port.shape()).as_deref() != Some(binding.shape())
                {
                    return Err(unsupported(format!(
                        "port '{}' expects {:?} {:?}, got {:?} {:?}",
                        port.name.as_deref().unwrap_or("<unnamed>"),
                        port.dtype(),
                        port.shape(),
                        binding.dtype(),
                        binding.shape()
                    )));
                }
            }
            let child = self.host_writer(native, region).ok_or_else(|| unsupported(format!(
                "output '{output}' belongs to region #{region} without synchronous Host access; leave that output unbound for readback"
            )))?;
            let regional = (input.map(subgraph_value_name), subgraph_value_name(out));
            // SAFETY: the mapped ports are exclusive to this region, and the
            // caller keeps each allocation borrowed until all loans retire.
            let loan = unsafe { binding.loan(child, Some(regional)) }?;
            loan.require_usable()?;
            let group = plan.regions.entry(region).or_default();
            group.inputs.extend(input);
            group.outputs.insert(out);
            group.loans.push(loan);
            group.order.push(index);
        }
        let extents = self.inputs.bind_extents(inputs, |id| past.contains(&id))?;

        let outputs = RegionOutputs::bound(self.outputs.len(), |outputs| {
            self.dispatch(
                native,
                inputs,
                &extents,
                lane,
                Publication {
                    bindings: Some(&mut plan),
                    outputs,
                },
            )
        })?;
        let mut stats = vec![DeviceBindingTransferStats::default(); external.len()];
        for group in plan.regions.values() {
            for (&index, loan) in group.order.iter().zip(&group.loans) {
                stats[index] = loan.transfer_stats();
            }
        }
        Ok((outputs, stats))
    }
}
