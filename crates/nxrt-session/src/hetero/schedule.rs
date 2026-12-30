//! Drive direct and routed bindings through one region schedule.

use super::*;

/// The schedule controls the port mapping and the lifetime of intermediate
/// values. Workspace ownership, batch progression and retirement order are
/// independent of that mapping.
pub(super) trait RegionSchedule {
    fn target(&self, index: usize) -> &RegionTarget;
    fn native(&mut self, index: usize, execution: RegionExecution<'_>) -> Result<()>;
    fn device(
        &mut self,
        index: usize,
        native: &mut NativeRegions,
    ) -> Result<(CompletedBatch, usize)>;
    fn retire(&mut self, index: usize, batch: CompletedBatch) -> Result<()>;
}

impl NativeRegions {
    pub(super) fn drive(
        &mut self,
        steps: std::ops::Range<usize>,
        schedule: &mut impl RegionSchedule,
    ) -> Result<()> {
        let mut next = steps.start;
        while next < steps.end {
            let (batch, advanced) = match schedule.target(next) {
                RegionTarget::Native(id) => {
                    schedule.native(next, self.activate(id.0)?)?;
                    (CompletedBatch::Ordinary(1), 0)
                }
                RegionTarget::Device(_) => schedule.device(next, self)?,
            };
            schedule.retire(next, batch)?;
            // CPU steps overlapped with a Device batch retired their own
            // last uses before the Device receipt arrived.
            next += batch.len() + advanced;
        }
        Ok(())
    }

    pub(crate) fn run_identity<T>(
        &mut self,
        bind: impl FnOnce(&mut Executor) -> Result<T>,
    ) -> Result<T> {
        let mut ports = IdentityPorts {
            bind: Some(bind),
            result: None,
        };
        self.drive(0..1, &mut ports)?;
        Ok(ports.result.expect("identity schedule ran its sole region"))
    }
}

// Statically dispatched so a single region needs no program allocation,
// resident table, Device lane or dynamic callback.
struct IdentityPorts<F, T> {
    pub(super) bind: Option<F>,
    pub(super) result: Option<T>,
}

impl<F: FnOnce(&mut Executor) -> Result<T>, T> RegionSchedule for IdentityPorts<F, T> {
    fn target(&self, _: usize) -> &RegionTarget {
        &RegionTarget::Native(NativeRegionId(0))
    }

    fn native(&mut self, _: usize, mut execution: RegionExecution<'_>) -> Result<()> {
        let bind = self.bind.take().expect("one identity region");
        self.result = Some(bind(execution.private_executor()?)?);
        Ok(())
    }

    fn device(&mut self, _: usize, _: &mut NativeRegions) -> Result<(CompletedBatch, usize)> {
        unreachable!("identity ports have a Native target")
    }

    fn retire(&mut self, _: usize, _: CompletedBatch) -> Result<()> {
        // Outputs already belong to the caller. There are no crossing edges.
        Ok(())
    }
}

pub(super) struct RoutedPorts<'a, 'input, 'ports, 'append, 'positions> {
    pub(super) routes: &'a mut RegionRouting,
    pub(super) inputs: RegionInputs<'input>,
    pub(super) maps: &'a [(ValueId, &'a nxrt_tensor::map_sequence::MapValue)],
    pub(super) residents: &'a mut RegionValues,
    // Independent CPU work cannot access the outstanding Device lane.
    pub(super) lane: Option<&'a mut DeviceLane>,
    pub(super) bindings: Option<&'a mut HostBindings<'ports>>,
    pub(super) append: Option<fixed_append::Submission<'append, 'positions>>,
}

impl RegionSchedule for RoutedPorts<'_, '_, '_, '_, '_> {
    fn target(&self, index: usize) -> &RegionTarget {
        &self.routes.program.steps[index].runner
    }

    fn native(&mut self, index: usize, execution: RegionExecution<'_>) -> Result<()> {
        self.routes.run_native_partition(
            execution,
            index,
            self.inputs,
            self.maps,
            self.residents,
            self.lane.as_deref_mut(),
            self.bindings.as_deref_mut(),
        )
    }

    fn device(
        &mut self,
        index: usize,
        native: &mut NativeRegions,
    ) -> Result<(CompletedBatch, usize)> {
        let lane = self.lane.as_deref_mut().ok_or_else(|| {
            SessionError::Internal(format!(
                "Device region {index} in an independent CPU range. Rebuild placement"
            ))
        })?;
        let mut run = DeviceRun {
            native,
            inputs: self.inputs,
            maps: self.maps,
            residents: self.residents,
            bound: self.bindings.as_deref(),
            cpu: Ok(0),
        };
        let device = self
            .routes
            .run_device_regions(index, &mut run, lane, self.append.as_mut());
        run.finish(index, device)
    }

    fn retire(&mut self, index: usize, batch: CompletedBatch) -> Result<()> {
        self.routes.retire_regions(
            index,
            batch,
            self.residents,
            self.lane
                .as_deref_mut()
                .and_then(|lane| lane.workspace.as_deref_mut()),
        )
    }
}

/// Borrow one invocation's bindings for the entire submission. Keep the
/// Host result separate until the Device receipt arrives. A CPU failure must
/// neither abandon an unfenced stream nor invalidate a healthy capture.
pub(super) struct DeviceRun<'a, 'input> {
    pub(super) native: &'a mut NativeRegions,
    pub(super) inputs: RegionInputs<'input>,
    pub(super) maps: &'a [(ValueId, &'a nxrt_tensor::map_sequence::MapValue)],
    pub(super) residents: &'a mut RegionValues,
    pub(super) bound: Option<&'a HostBindings<'a>>,
    pub(super) cpu: Result<usize>,
}

impl DeviceRun<'_, '_> {
    pub(super) fn advance(&mut self, executor: &mut RegionRouting, next: usize) {
        let RegionTarget::Device(last) = &executor.program.steps[next - 1].runner else {
            unreachable!("last submitted Device call");
        };
        // Caller writes are externally visible. Stop at the first such
        // writer until the pending Device submission has succeeded.
        let mut count = last.independent_cpu;
        if let Some(bound) = self.bound {
            count = (next..next + count)
                .take_while(|&index| !bound.has_bindings(index))
                .count();
        }
        if count == 0 {
            return;
        }
        let _span = nxrt_tracer::current_context()
            .or_else(nxrt_tracer::global_context)
            .map(|trace| {
                let mut span = trace.span("session.independent_cpu_regions", "session");
                span.set_args(nxrt_tracer::Args::new().with("regions", count as u64));
                span
            });
        self.cpu = self
            .native
            .drive(
                next..next + count,
                &mut RoutedPorts {
                    routes: executor,
                    inputs: self.inputs,
                    maps: self.maps,
                    residents: self.residents,
                    lane: None,
                    bindings: None,
                    append: None,
                },
            )
            .map(|()| count);
    }

    pub(super) fn finish(
        self,
        start: usize,
        device: Result<CompletedBatch>,
    ) -> Result<(CompletedBatch, usize)> {
        match (device, self.cpu) {
            (Err(device), Err(host)) => Err(SessionError::Internal(format!(
                "Device region {start} failed: {device}. Independent CPU execution also failed: {host}"
            ))),
            (calls, cpu) => Ok((calls?, cpu?)),
        }
    }
}
