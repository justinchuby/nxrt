//! Persistent row inputs on one executor. These bindings are a disposable
//! read cache. The page store alone owns the committed versions.
use super::dispatch::{POOL_PORTS, ReaderPorts, Refresh, Staged};
use super::{
    PagedKvStore, Placement, ReplicaInput, ReplicaLayout, ReplicaWrites, Source, index_rows,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::DataType;
use nxrt_session::{
    DeviceGraphCaptureResult, DeviceGraphReplayResult, DeviceIoBinding, InferenceSession, Tensor,
};

enum Phase {
    Eager,
    Warmup,
    Record,
    Replay,
    Failed,
}

pub(super) struct BoundPools {
    pub(super) ports: Vec<DeviceIoBinding>,
    pub(super) decline: Option<String>,
    phase: Phase,
    layer: usize,
    resident: Option<Vec<Option<Source>>>,
    // A cold sparse hint only initializes requested pages. No consumer
    // can see the table or untouched padding until a complete upload.
    complete: bool,
    placement: Placement,
    table: Tensor,
    page: Tensor,
    downloads: Vec<Tensor>,
}

impl BoundPools {
    pub(super) fn new(
        session: &InferenceSession,
        layout: ReplicaLayout,
        plan: &ReaderPorts,
        capture: bool,
        layer: usize,
    ) -> Result<Self> {
        let shapes = &plan.shapes;
        let inputs = session.inputs();
        let outputs = session.outputs();
        ensure!(
            inputs.len() == POOL_PORTS + plan.stages.len()
                && outputs.len() == shapes.len() - inputs.len(),
            "placement changed the paged reader ports, use the ordinary tensor reader"
        );
        for (port, (name, dtype, shape)) in inputs.iter().chain(outputs).zip(shapes) {
            ensure!(
                port.name == *name
                    && port.dtype == *dtype
                    && nxrt_ir::as_static_shape(&port.shape).as_ref() == Some(shape),
                "paged binding '{name}' requires {dtype:?} {shape:?}, check reader placement"
            );
        }
        let mut ports = Vec::with_capacity(shapes.len());
        for (i, (name, dtype, shape)) in shapes.iter().enumerate() {
            let binding = if i >= inputs.len() {
                session.allocate_device_output_binding(
                    name.as_str(),
                    *dtype,
                    shape.clone(),
                    shape.clone(),
                )
            } else {
                session.allocate_device_binding(
                    name.as_str(),
                    None::<String>,
                    *dtype,
                    shape.clone(),
                    shape.clone(),
                )
            };
            let binding = binding.with_context(|| format!(
                "allocate paged binding '{name}', select an executor with persistent I/O or use the ordinary tensor reader"
            ))?;
            ensure!(
                binding.device() == session.device_id()
                    && Some(binding.allocation_bytes())
                        == nxrt_ir::checked_expected_bytes(*dtype, shape),
                "paged binding '{name}' requires a contiguous payload on {:?}, use the ordinary tensor reader",
                session.device_id()
            );
            ports.push(binding);
        }
        let host = session.host_tensor_allocator()?;
        let stride = ports[1].allocation_bytes().max(ports[2].allocation_bytes()) / layout.blocks;
        Ok(Self {
            ports,
            layer,
            decline: None,
            phase: if capture { Phase::Warmup } else { Phase::Eager },
            placement: Placement::default(),
            resident: None,
            complete: false,
            table: host.zeros(DataType::Int32, shapes[0].2.clone())?,
            page: host.zeros(DataType::Uint8, vec![stride])?,
            downloads: shapes[inputs.len()..]
                .iter()
                .map(|(_, dtype, shape)| host.zeros(*dtype, shape.clone()))
                .collect::<Result<_, _>>()?,
        })
    }

    pub(super) fn upload(
        &mut self,
        store: &PagedKvStore,
        layout: ReplicaLayout,
        inputs: &[ReplicaInput<'_>],
        max_upload_bytes: Option<usize>,
    ) -> Result<ReplicaWrites> {
        ensure!(
            !matches!(self.phase, Phase::Failed),
            "paged reader execution failed previously, rebuild the bound reader before retrying"
        );
        let loan = store.read()?;
        let cache = loan.cache();
        let rows = index_rows(store, cache, layout, inputs, super::Indices::Table)?;
        let placement = &mut self.placement;
        placement.build(
            cache,
            &rows,
            layout,
            self.resident.as_deref(),
            max_upload_bytes.is_some(),
        )?;
        let sparse = max_upload_bytes.is_some() && placement.required.len() < layout.blocks;
        let complete = self.complete && self.resident.is_some();
        let size = cache.page_table.page_size();
        let needed = |(_, update): &(usize, super::PageUpdate)| !sparse || update.source.is_some();
        // Price the same changed spans and table words that the writer
        // will submit. Refusal leaves even the previous residency map intact.
        if let Some(limit) = max_upload_bytes {
            let stride = self.ports[1..POOL_PORTS]
                .iter()
                .map(|port| port.allocation_bytes() / layout.blocks / size)
                .sum::<usize>();
            let old = self.resident.as_deref();
            let changed_rows = placement
                .updates(old, size, complete)
                .filter(needed)
                .map(|(_, update)| update.end - update.keep)
                .sum::<usize>();
            let words = if sparse {
                0
            } else if !complete {
                layout.batch * layout.blocks_per_sequence
            } else {
                let table = self.table.try_as_host_bytes()?;
                placement
                    .table(&rows)
                    .zip(table.chunks_exact(4))
                    .filter(|(word, prior)| word.to_ne_bytes() != *prior)
                    .count()
            };
            let bytes = changed_rows
                .checked_mul(stride)
                .and_then(|kv| kv.checked_add(words * 4))
                .context("prefetch transfer size overflow, reduce the replica capacity")?;
            ensure!(
                bytes <= limit,
                "paged prefetch needs {bytes} upload bytes, limit {limit}, reduce the working set or wait for demand"
            );
        }
        // A ranged write may fail after changing memory. Trust no cached bytes
        // again until a complete refresh (including all padding) succeeds.
        let old = self.resident.take();
        let mut writes = ReplicaWrites::default();
        for (slot, update) in placement
            .updates(old.as_deref(), size, complete)
            .filter(needed)
        {
            for (i, port) in self.ports[1..POOL_PORTS].iter_mut().enumerate() {
                let stride = port.allocation_bytes() / layout.blocks;
                let scratch = &mut self.page.unique_host_bytes_mut()?[..stride];
                let span = update.apply(scratch, cache, 2 * self.layer + i, &mut writes)?;
                port.write_bytes(slot * stride + span.start, &scratch[span])
                    .with_context(|| {
                        format!(
                            "upload paged KV component {i} at slot {slot}, retry the entire batch"
                        )
                    })?;
            }
            writes.pages += usize::from(update.source.is_some());
        }
        if sparse {
            // Preserve identities only for untouched slots. Query placement
            // will recheck generation and lengths and build the actual table.
            if let Some(previous) = &old {
                for (slot, prior) in placement.slots.iter_mut().zip(previous) {
                    if slot.is_none() {
                        *slot = *prior;
                    }
                }
            }
            self.complete = complete;
            self.resident = Some(placement.finish(old));
            return Ok(writes);
        }
        let bytes = self.table.unique_host_bytes_mut()?;
        let mut start = None;
        for (i, value) in placement.table(&rows).enumerate() {
            let offset = i * 4;
            let word = value.to_ne_bytes();
            if !complete || bytes[offset..offset + 4] != word {
                start.get_or_insert(offset);
                bytes[offset..offset + 4].copy_from_slice(&word);
                writes.index_bytes += 4;
            } else if let Some(begin) = start.take() {
                self.ports[0]
                    .write_bytes(begin, &bytes[begin..offset])
                    .context("upload paged block indices, retry the entire batch")?;
            }
        }
        if let Some(begin) = start {
            self.ports[0]
                .write_bytes(begin, &bytes[begin..])
                .context("upload final paged block indices, retry the entire batch")?;
        }
        self.complete = true;
        self.resident = Some(placement.finish(old));
        Ok(writes)
    }

    pub(super) fn read(
        &mut self,
        session: &mut InferenceSession,
        staging: &[Staged],
        refresh: Refresh,
    ) -> Result<&[Tensor]> {
        let outputs = POOL_PORTS + staging.len();
        for (port, input) in self.ports[POOL_PORTS..outputs].iter_mut().zip(staging) {
            if input.source.active(refresh) {
                let bytes = input.tensor.try_as_host_bytes()?;
                let mut upload = |span: std::ops::Range<usize>| {
                    port.write_bytes(span.start, &bytes[span])
                        .with_context(|| format!("upload paged input {}", input.name))
                };
                if let Some(spans) = &input.changes {
                    for span in spans {
                        upload(span.clone())?;
                    }
                } else {
                    upload(0..bytes.len())?;
                }
            }
        }
        // Only an explicit pre-submit decline can fall back. A failed launch
        // or download leaves no proof that these addresses are reusable.
        let previous = std::mem::replace(&mut self.phase, Phase::Failed);
        let result = self.execute(session, previous).and_then(|next| {
            for (port, download) in self.ports[outputs..].iter_mut().zip(&mut self.downloads) {
                port.read_bytes_into(download.unique_host_bytes_mut()?)
                    .with_context(|| {
                        format!(
                            "complete paged reader and download output {:?}",
                            port.output_name()
                        )
                    })?;
            }
            Ok(next)
        });
        self.phase = match result {
            Ok(next) => next,
            Err(error) => {
                let sync = self.ports[outputs].allocator().sync();
                let reset = session.reset_device_graph();
                if sync.is_err() || reset.is_err() {
                    return Err(error.context(format!("retiring failed paged reader (sync {sync:?}, reset {reset:?}), rebuild the executor")));
                }
                return Err(error);
            }
        };
        Ok(&self.downloads)
    }

    fn execute(&mut self, session: &mut InferenceSession, previous: Phase) -> Result<Phase> {
        let (outputs, next) = match previous {
            Phase::Warmup => (
                session.run_with_device_bindings(&[], &mut self.ports)?,
                Phase::Record,
            ),
            Phase::Eager => (
                session.run_with_device_bindings(&[], &mut self.ports)?,
                Phase::Eager,
            ),
            Phase::Record => {
                match session.try_capture_with_device_bindings(&[], &mut self.ports)? {
                    DeviceGraphCaptureResult::Captured(outputs) => (outputs.into(), Phase::Replay),
                    DeviceGraphCaptureResult::NotCapturable(report) => {
                        self.decline = Some(report.to_string());
                        (
                            session.run_with_device_bindings(&[], &mut self.ports)?,
                            Phase::Eager,
                        )
                    }
                }
            }
            Phase::Replay => match session.replay_device_graph(&mut self.ports)? {
                DeviceGraphReplayResult::Replayed => return Ok(Phase::Replay),
                DeviceGraphReplayResult::ExecutedAndRetired => return Ok(Phase::Warmup),
                DeviceGraphReplayResult::NotExecuted => (
                    session.run_with_device_bindings(&[], &mut self.ports)?,
                    Phase::Record,
                ),
            },
            Phase::Failed => anyhow::bail!("rebuild the bound paged reader after failed execution"),
        };
        ensure!(
            outputs.len() == self.downloads.len() && outputs.iter().all(Option::is_none),
            "executor did not bind all paged outputs, select an executor with persistent outputs"
        );
        Ok(next)
    }
}
