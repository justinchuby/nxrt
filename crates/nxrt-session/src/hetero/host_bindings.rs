//! Routing for invocation-owned Host buffers. The session stores only port
//! identities. Addresses and owners live in one synchronous invocation.
use super::*;
use crate::{DeviceBindingOutputs, DeviceBindingTransferStats, ExternalTensorBinding};
use nxrt_executor::selected::{BoundRun, HostWriter, KvTail};

struct BoundaryPort {
    value: ValueId,
    region: usize,
    local: Arc<str>,
}

impl BoundaryPort {
    fn new(value: ValueId, region: usize) -> Self {
        Self {
            value,
            region,
            local: subgraph_value_name(value).into(),
        }
    }
}

#[derive(Default)]
pub(super) struct BoundaryPorts {
    inputs: HashMap<String, BoundaryPort>,
    outputs: HashMap<String, BoundaryPort>,
}

impl BoundaryPorts {
    fn index(program: &RegionProgram) -> Self {
        let graph = &program.graph;
        let parts = &program.steps;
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
                        .insert(name.clone(), BoundaryPort::new(feed.value, index))
                        .is_some()
                {
                    shared.insert(feed.value);
                }
            }
            for &id in &program.plan.partitions[index].outputs {
                let value = graph.value(id);
                if value.is_graph_output()
                    && let Some(name) = &value.name
                {
                    ports
                        .outputs
                        .insert(name.clone(), BoundaryPort::new(id, index));
                }
            }
        }
        ports.inputs.retain(|_, port| !shared.contains(&port.value));
        ports
            .outputs
            .retain(|_, port| !consumed.contains(&port.value));
        ports
    }

    fn output(&self, name: &str) -> Result<&BoundaryPort> {
        self.outputs.get(name).ok_or_else(|| {
            unsupported(format!(
                "output '{name}' must be a produced graph output with no other consuming region"
            ))
        })
    }

    fn pair(&self, input: &str, output: &str) -> Result<(&BoundaryPort, &BoundaryPort)> {
        let out = self.output(output)?;
        let past = self.inputs.get(input)
            .filter(|port| port.region == out.region)
            .ok_or_else(|| unsupported(format!(
                "input '{input}' must be read exclusively by the region writing '{output}' and cannot also be returned"
            )))?;
        Ok((past, out))
    }

    pub(super) fn paired_values(
        &self,
        input: &str,
        output: &str,
    ) -> Result<(usize, ValueId, ValueId)> {
        let (past, out) = self.pair(input, output)?;
        Ok((out.region, past.value, out.value))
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
pub(super) struct RegionBindings<'a> {
    pub(super) persistent: Vec<nxrt_executor::selected::RegionBinding<'a>>,
    pub(super) loans: Vec<DeviceIoBinding>,
    order: Vec<usize>,
}

#[derive(Default)]
pub(super) struct HostBindings<'a> {
    // Allocate a slot only for regions the caller has actually bound.
    // Slot membership alone never implies a dependency on caller storage.
    slots: HashMap<usize, usize>,
    groups: Vec<RegionBindings<'a>>,
    pub(super) bound: HashSet<ValueId>,
}

impl<'a> HostBindings<'a> {
    fn group(&mut self, region: usize) -> &mut RegionBindings<'a> {
        let slot = self.slots.entry(region).or_insert_with(|| {
            self.groups.push(RegionBindings::default());
            self.groups.len() - 1
        });
        &mut self.groups[*slot]
    }

    fn active_slot(&self, region: usize) -> Option<usize> {
        let slot = *self.slots.get(&region)?;
        let group = &self.groups[slot];
        (!group.persistent.is_empty() || !group.loans.is_empty()).then_some(slot)
    }

    pub(super) fn has_bindings(&self, region: usize) -> bool {
        self.active_slot(region).is_some()
    }

    pub(super) fn caller(
        &mut self,
        region: usize,
    ) -> Option<(&HashSet<ValueId>, &mut RegionBindings<'a>)> {
        let slot = self.active_slot(region)?;
        Some((&self.bound, &mut self.groups[slot]))
    }

    #[cfg(test)]
    pub(super) fn parked_groups(&self) -> Vec<(usize, usize, usize)> {
        assert!(self.bound.is_empty());
        assert_eq!(self.slots.len(), self.groups.len());
        self.groups
            .iter()
            .map(|group| {
                assert!(group.persistent.is_empty());
                assert!(group.loans.is_empty());
                assert!(group.order.is_empty());
                (
                    group.persistent.capacity(),
                    group.loans.capacity(),
                    group.order.capacity(),
                )
            })
            .collect()
    }

    /// Drop loans and projections on success and on error. Rebuild the
    /// borrowed vectors from empty iterators so no caller lifetime escapes.
    fn recycle(mut self) -> HostBindings<'static> {
        self.bound.clear();
        let groups = self
            .groups
            .into_iter()
            .map(|mut group| {
                group.persistent.clear();
                group.loans.clear();
                group.order.clear();
                RegionBindings {
                    persistent: group
                        .persistent
                        .into_iter()
                        .map(|_| unreachable!())
                        .collect(),
                    loans: group.loans,
                    order: group.order,
                }
            })
            .collect();
        HostBindings {
            slots: self.slots,
            groups,
            bound: self.bound,
        }
    }
}

impl crate::InferenceSession {
    /// Allocate only the requested draft rows on the compiled Host writer.
    /// Allocation grants no permission to compute into this shorter output.
    /// Use `run_host_inputs_with_retained_kv_tails` to validate the complete
    /// set of loans and the current history on every invocation.
    pub fn allocate_retained_kv_tail(
        &self,
        past: &str,
        present: &str,
        positions: &str,
        dtype: DataType,
        history: [usize; 4],
        rows: usize,
    ) -> Result<DeviceIoBinding> {
        let [batch, heads, capacity, width] = history;
        if batch != 1
            || heads == 0
            || width == 0
            || rows == 0
            || rows >= capacity
            || self
                .host_alias_writer(past, present, positions)
                .and_then(|node| {
                    crate::plugin_interop::plugin_host_retained_kv_tail_rows(
                        node, past, present, positions,
                    )
                })
                .is_none_or(|limit| rows > limit as usize)
        {
            return Err(SessionError::UnsupportedModel {
                reason: format!(
                    "no retained Host writer admits {rows} draft rows for '{past}' {history:?} to '{present}' at '{positions}'. Use the ordinary full output"
                ),
            });
        }
        let child = self
            .exec
            .binding_executor(None, Some(present), dtype, &history, &history)?;
        let shape = vec![batch, heads, rows, width];
        Ok(
            child.allocate_device_output_binding(
                present.to_owned(),
                dtype,
                shape.clone(),
                shape,
            )?,
        )
    }

    /// Verify an in-place Host update against the actual compiled writer.
    /// Supply the original graph names and the exact update geometry.
    /// A routed plan requires this proof before allocating or executing a
    /// persistent input/output pair. The proof belongs to this plan only.
    /// A failed call may still modify the declared rows. Use separate buffers
    /// when replacement must be atomic.
    pub fn prepare_host_alias(
        &mut self,
        input: &str,
        output: &str,
        slot: &str,
        axis: u32,
        rows: u32,
    ) -> Result<()> {
        if rows == 0
            || !self
                .host_alias_writer(input, output, slot)
                .is_some_and(|writer| {
                    crate::plugin_interop::plugin_supports_host_alias(
                        writer, input, output, slot, axis, rows,
                    )
                })
        {
            return Err(SessionError::UnsupportedModel {
                reason: format!(
                    "no compiled Host writer certifies '{input}' to '{output}' at '{slot}' on axis {axis} for {rows} rows. Bind a separate output"
                ),
            });
        }
        if let Some((routing, _)) = self.exec.routed_mut() {
            let (_, past, present) = routing.boundary_ports().paired_values(input, output)?;
            routing.persistent_aliases.insert((past, present));
        }
        Ok(())
    }
}

impl SessionPlan {
    pub(crate) fn binding_executor(
        &self,
        input: Option<&str>,
        output: Option<&str>,
        dtype: DataType,
        physical: &[usize],
        logical: &[usize],
    ) -> Result<&Executor> {
        if let Some(single) = self.single() {
            return Ok(single);
        }
        if physical != logical {
            return Err(unsupported(format!(
                "binding {:?} requires identical static extents, got logical {logical:?} and physical {physical:?}",
                output.or(input)
            )));
        }
        let routes = self.routing().expect("routed session");
        let (_, child) = routes.persistent_route(
            self.native_regions().as_slice(),
            input,
            output,
            dtype,
            physical,
        )?;
        Ok(child)
    }
}

struct HostRoute<'a> {
    region: usize,
    input: Option<&'a BoundaryPort>,
    output: Option<&'a BoundaryPort>,
}

impl HostRoute<'_> {
    fn claim(&self, bound: &mut HashSet<ValueId>, graph: &Graph) -> Result<()> {
        // BoundaryPorts admits exclusive external inputs and terminal outputs.
        // Neither can appear as another region's feed or in the opposite role.
        for (role, port) in [("input", self.input), ("output", self.output)] {
            if let Some(port) = port
                && !bound.insert(port.value)
            {
                return Err(unsupported(format!(
                    "duplicate binding for {role} '{}'",
                    graph
                        .value(port.value)
                        .name
                        .as_deref()
                        .unwrap_or("<unnamed>")
                )));
            }
        }
        Ok(())
    }
}

impl RegionRouting {
    pub(super) fn boundary_ports(&self) -> &BoundaryPorts {
        self.program
            .boundary_ports
            .get_or_init(|| BoundaryPorts::index(&self.program))
    }

    fn host_writer<'a>(&self, native: &'a [Executor], region: usize) -> Option<&'a Executor> {
        let RegionTarget::Native(index) = self.program.steps[region].runner else {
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
    ) -> Option<HostWriter<'a>> {
        let (past, out) = self.boundary_ports().pair(input, output).ok()?;
        let region = out.region;
        let part = &self.program.steps[region];
        // Only a source offer was compiled against the original port names.
        // Extracted subgraphs can have a different plugin namespace.
        let PartitionExecution::CompiledHost(_) = self.program.plan.partitions[region].execution
        else {
            return None;
        };
        let child = self.host_writer(native, region)?;
        let data = part
            .input_feeds
            .iter()
            .find(|feed| feed.value == past.value)?;
        let index = part.input_feeds.iter().find(|feed| {
            matches!(feed.source, InputSource::External)
                && !self.program.graph.is_initializer(feed.value)
                && self.program.graph.value(feed.value).name.as_deref() == Some(slot)
        })?;
        child.host_writer(&data.name, &out.local, &index.name)
    }

    fn persistent_route<'a>(
        &self,
        native: &'a [Executor],
        input: Option<&str>,
        output: Option<&str>,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<(HostRoute<'_>, &'a Executor)> {
        let (route, child) = self.host_route(native, input, output, dtype, shape)?;
        if let Some((past, present)) = route.input.zip(route.output)
            && !self
                .persistent_aliases
                .contains(&(past.value, present.value))
        {
            return Err(unsupported(format!(
                "persistent alias '{}' to '{}' needs prepare_host_alias approval from its compiled writer",
                input.unwrap_or_default(),
                output.unwrap_or_default()
            )));
        }
        Ok((route, child))
    }

    fn host_route<'a>(
        &self,
        native: &'a [Executor],
        input: Option<&str>,
        output: Option<&str>,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<(HostRoute<'_>, &'a Executor)> {
        let ports = self.boundary_ports();
        let route = if let Some(name) = output {
            let (input, out) = match input {
                Some(input) => {
                    let (past, out) = ports.pair(input, name)?;
                    (Some(past), out)
                }
                None => (None, ports.output(name)?),
            };
            HostRoute {
                region: out.region,
                input,
                output: Some(out),
            }
        } else {
            let name = input
                .ok_or_else(|| unsupported("a binding needs an input or output name".into()))?;
            let port = ports.inputs.get(name).ok_or_else(|| unsupported(format!(
                "input '{name}' must be an exclusive external input of one region and cannot also be returned"
            )))?;
            HostRoute {
                region: port.region,
                input: Some(port),
                output: None,
            }
        };
        for boundary in route.input.into_iter().chain(route.output) {
            let port = self.program.graph.value(boundary.value);
            if port.dtype().bit_size() == 0
                || port.dtype() != dtype
                || !port
                    .shape()
                    .iter()
                    .copied()
                    .eq(shape.iter().copied().map(nxrt_ir::Dim::Static))
            {
                return Err(unsupported(format!(
                    "port '{}' expects {:?} {:?}, got {dtype:?} {shape:?}",
                    port.name.as_deref().unwrap_or("<unnamed>"),
                    port.dtype(),
                    port.shape()
                )));
            }
        }
        let child = self.host_writer(native, route.region).ok_or_else(|| {
            let port = match output {
                Some(name) => format!("output '{name}'"),
                None => format!("input '{}'", input.unwrap_or_default()),
            };
            unsupported(format!("{port} belongs to region #{} without synchronous Host access; leave that port unbound for transfer", route.region))
        })?;
        Ok((route, child))
    }

    pub(super) fn dispatch_bindings(
        &mut self,
        native: &mut NativeRegions,
        inputs: RegionInputs<'_>,
        plan: &mut HostBindings<'_>,
        submission: DeviceSubmission<'_, '_>,
    ) -> Result<DeviceBindingOutputs> {
        self.bind_inputs(inputs, |id| plan.bound.contains(&id))?;
        RegionOutputs::bound(self.program.outputs.len(), |outputs| {
            self.dispatch(
                native,
                inputs,
                submission,
                Publication {
                    bindings: (!plan.bound.is_empty()).then_some(plan),
                    maps: &[],
                    outputs,
                },
            )
        })
    }

    fn claim_persistent<'a>(
        &self,
        native: &'a [Executor],
        binding: &DeviceIoBinding,
        tail: Option<&KvTail>,
        bound: &mut HashSet<ValueId>,
    ) -> Result<(HostRoute<'_>, &'a Executor)> {
        let input = binding.binds_input().then(|| binding.input_name());
        let output = binding.output_name();
        let (route, child) = self.persistent_route(
            native,
            input,
            output,
            binding.dtype,
            tail.map_or(binding.physical_shape(), |tail| tail.history().as_slice()),
        )?;
        let name = output.or(input).unwrap_or_default();
        child
            .validate_binding_domain(binding)
            .map_err(|error| unsupported(error.to_string()))?;
        if binding.logical_shape() != binding.physical_shape() {
            return Err(unsupported(format!(
                "port '{name}' needs a full static binding, got logical {:?} and physical {:?}",
                binding.logical_shape(),
                binding.physical_shape()
            )));
        }
        let required = nxrt_tensor::tensor::required_binding_bytes(
            binding.dtype,
            binding.physical_shape(),
            name,
        )?;
        nxrt_tensor::tensor::validate_binding_capacity(
            name,
            binding.dtype,
            binding.physical_shape(),
            required,
            binding.allocation_bytes(),
        )?;
        if child.provider().commits_on_demand()
            && binding.committed_bytes() < binding.allocation_bytes()
        {
            return Err(unsupported(format!(
                "port '{name}' requires fully committed storage for a static Host region"
            )));
        }
        route.claim(bound, &self.program.graph)?;
        Ok((route, child))
    }

    fn prepare_workspaces(
        &mut self,
        native: &mut NativeRegions,
        lane: Option<&mut DeviceLane>,
    ) -> Result<crate::WorkspacePreparationReport> {
        use crate::WorkspacePreparationReport;
        self.settle_submissions()?;
        let report = native.prepare()?;
        let Some(first) = self.program.first_device() else {
            return Ok(report);
        };
        // A budget or a past run cannot certify a future stream. A retained
        // lane can ask the same compiled call and stream as eager dispatch.
        let stream = if let Some(lane) = lane {
            self.ensure_device_stream(lane)?;
            lane.stream.as_ref()
        } else {
            None
        };
        let mut pending = Vec::new();
        for (index, part) in self.program.steps.iter().enumerate().skip(first) {
            let RegionTarget::Device(call) = &part.runner else {
                continue;
            };
            if !stream.is_some_and(|s| call.invocation.supports_ordered_dispatch_on(s)) {
                pending.push(format!(
                    "Device region #{index} requires scratch admission or a scratch-free certificate on its execution stream"
                ));
            }
        }
        if pending.is_empty() {
            return Ok(report);
        }
        Ok(report.merge(WorkspacePreparationReport::Deferred {
            known: crate::WorkspaceBounds::NONE,
            pending,
        }))
    }
}

#[derive(Clone, Copy)]
enum BindingPhase {
    Reserve,
    Execute,
}

// The schedule supplies either the already activated executor or a set of
// projected ports. Only the latter needs a region map and an execution lane.
enum BindingPorts<'a, 'call> {
    Identity(&'a mut Executor),
    Projected {
        routes: &'a mut RegionRouting,
        native: &'a mut NativeRegions,
        plan: &'a mut HostBindings<'call>,
        lane: Option<&'a mut DeviceLane>,
    },
}

impl SessionPlan {
    fn with_binding_ports<'call, T>(
        &mut self,
        lane: Option<&mut DeviceLane>,
        phase: BindingPhase,
        invoke: impl FnOnce(BindingPorts<'_, 'call>) -> Result<T>,
    ) -> Result<T> {
        if let Some((routes, native)) = self.routed_mut() {
            // Capacity checks need only the value set. Leave any parked
            // group table untouched, even after a large mixed invocation.
            let mut plan = match phase {
                BindingPhase::Reserve => HostBindings {
                    bound: std::mem::take(&mut routes.scratch_bindings.bound),
                    ..HostBindings::default()
                },
                BindingPhase::Execute => std::mem::take(&mut routes.scratch_bindings),
            };
            let result = invoke(BindingPorts::Projected {
                routes,
                native,
                plan: &mut plan,
                lane,
            });
            match phase {
                BindingPhase::Reserve => {
                    plan.bound.clear();
                    routes.scratch_bindings.bound = plan.bound;
                }
                BindingPhase::Execute => routes.scratch_bindings = plan.recycle(),
            }
            return result;
        }
        self.run_identity("region bindings", |exec| {
            invoke(BindingPorts::Identity(exec))
        })
    }

    pub(crate) fn prepare_with_device_bindings(
        &mut self,
        inputs: &[(&str, &Tensor)],
        bindings: &mut [DeviceIoBinding],
        lane: Option<&mut DeviceLane>,
    ) -> Result<crate::WorkspacePreparationReport> {
        self.ensure_original_host_arena()?;
        self.with_binding_ports(lane, BindingPhase::Reserve, |ports| match ports {
            BindingPorts::Identity(exec) => {
                Ok(exec.prepare_with_device_bindings(inputs, bindings)?)
            }
            BindingPorts::Projected {
                routes,
                native,
                plan,
                lane,
            } => {
                // Admission needs the same owner and port checks as execution.
                // It never borrows an address or creates a projected group.
                for binding in bindings {
                    routes.claim_persistent(native, binding, None, &mut plan.bound)?;
                }
                routes.bind_inputs(RegionInputs::Tensors(inputs), |id| plan.bound.contains(&id))?;
                routes.prepare_workspaces(native, lane)
            }
        })
    }

    pub(crate) fn submit_bound(
        &mut self,
        run: BoundRun<'_>,
        lane: Option<&mut DeviceLane>,
    ) -> Result<DeviceBindingOutputs> {
        self.with_binding_ports(lane, BindingPhase::Execute, |ports| match ports {
            BindingPorts::Identity(exec) => Ok(run.execute(exec)?),
            BindingPorts::Projected {
                routes,
                native,
                plan,
                lane,
            } => {
                let (inputs, bindings) = run.project();
                for (binding, tail) in bindings {
                    let (route, child) =
                        routes.claim_persistent(native, binding, tail, &mut plan.bound)?;
                    let mut port = nxrt_executor::selected::RegionBinding::new(
                        binding,
                        route.input.map(|port| port.local.clone()),
                        route.output.map(|port| port.local.clone()),
                    )?;
                    if let Some(tail) = tail {
                        port.project_tail(child, tail)?;
                    }
                    plan.group(route.region).persistent.push(port);
                }
                routes.dispatch_bindings(native, inputs, plan, DeviceSubmission::Ordinary(lane))
            }
        })
    }

    /// # Safety
    /// The caller must meet the lifetime and alias contract of
    /// InferenceSession::run_with_external_tensor_bindings.
    pub(crate) unsafe fn run_external(
        &mut self,
        inputs: RegionInputs<'_>,
        external: &mut [ExternalTensorBinding<'_>],
        lane: Option<&mut DeviceLane>,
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
            return Err(SessionError::UnsupportedModel {
                reason: format!(
                    "external port '{}' requires certified Host access. Use a CPU-accessible allocation or supply an ordinary tensor",
                    binding.name()
                ),
            });
        }
        self.with_binding_ports(lane, BindingPhase::Execute, |ports| {
            // SAFETY: the caller holds the owners through synchronous return.
            unsafe { ports.execute_external(inputs, external) }
        })
    }
}

impl BindingPorts<'_, '_> {
    /// # Safety
    /// All owners must satisfy the session's external binding contract until
    /// the complete invocation returns, including on failure.
    unsafe fn execute_external(
        mut self,
        inputs: RegionInputs<'_>,
        external: &mut [ExternalTensorBinding<'_>],
    ) -> Result<(DeviceBindingOutputs, Vec<DeviceBindingTransferStats>)> {
        let mut local = RegionBindings::default();
        if matches!(self, Self::Identity(_)) {
            local.loans.reserve_exact(external.len());
        }
        for (index, binding) in external.iter_mut().enumerate() {
            let (child, group, regional) = match &mut self {
                Self::Identity(exec) => (&**exec, &mut local, None),
                Self::Projected {
                    routes,
                    native,
                    plan,
                    ..
                } => {
                    let (input, output) = binding.ports();
                    let (route, child) = routes.host_route(
                        native,
                        input,
                        output,
                        binding.dtype(),
                        binding.shape(),
                    )?;
                    route.claim(&mut plan.bound, &routes.program.graph)?;
                    let names = (
                        route.input.map(|port| port.local.as_ref()),
                        route.output.map(|port| port.local.as_ref()),
                    );
                    (child, plan.group(route.region), Some(names))
                }
            };
            // SAFETY: these are the same ports on their owning executor.
            // The caller keeps the allocation borrowed across dispatch.
            let loan = unsafe { binding.loan(child, regional) }?;
            // Increasing caller indices can only diverge from local indices
            // once. Materialize the permutation only for a split group.
            if group.loans.len() != index {
                if group.order.is_empty() {
                    group.order.extend(0..group.loans.len());
                }
                group.order.push(index);
            }
            group.loans.push(loan);
        }
        let (outputs, groups) = match self {
            Self::Identity(exec) => (
                exec.run_with_scoped_device_bindings(inputs, &mut local.loans)?,
                std::slice::from_mut(&mut local),
            ),
            Self::Projected {
                routes,
                native,
                plan,
                lane,
            } => (
                routes.dispatch_bindings(native, inputs, plan, DeviceSubmission::Ordinary(lane))?,
                plan.groups.as_mut_slice(),
            ),
        };
        let mut stats = vec![DeviceBindingTransferStats::default(); external.len()];
        for group in groups {
            let order = &group.order;
            assert!(order.is_empty() || order.len() == group.loans.len());
            for (local, loan) in group.loans.drain(..).enumerate() {
                let index = order.get(local).copied().unwrap_or(local);
                // SAFETY: scoped execution and every projected Host writer
                // have completed, even when all outputs were bound.
                stats[index] = unsafe { loan.retire_completed_loan() }?;
            }
        }
        Ok((outputs, stats))
    }
}
